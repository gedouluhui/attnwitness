"""Lazy, offline Transformers mask-builder adapter.

The module itself imports only NumPy and AttnWitness. Transformers and PyTorch are
loaded only when their real builder is requested; injected builders can therefore
be tested with the base installation alone.
"""
import importlib
import inspect
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .audit import audit
from .contracts import ContractError, positive_int


def _optional_module(name):
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        extra = 'transformers' if name == 'transformers' else 'torch'
        raise ContractError(f'The real mask builder requires the optional {extra} dependency; '
                            'install attnwitness[transformers]') from exc


def _as_numpy(value, name, budget):
    if value is None:
        return None
    if type(value) is np.ndarray:
        if value.size > budget:
            raise ContractError(f'{name} exceeds the cell budget before conversion')
        return value
    if type(value).__module__.split('.')[0] == 'torch':
        torch = _optional_module('torch')
        if type(value) is not torch.Tensor:
            raise ContractError(f'{name} must be a plain torch.Tensor')
        if value.device.type != 'cpu' or value.layout != torch.strided:
            raise ContractError(f'{name} must be a dense CPU tensor')
        if value.numel() > budget:
            raise ContractError(f'{name} exceeds the cell budget before conversion')
        try:
            return value.detach().numpy()
        except (TypeError, RuntimeError) as exc:
            raise ContractError(f'{name} cannot be represented as a NumPy view') from exc
    raise ContractError(f'{name} must be a numpy.ndarray, torch.Tensor, or nested sequence')


def _input_ids(value, budget):
    if isinstance(value, (list, tuple)):
        try:
            value = np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise ContractError('input_ids must be a rectangular integer sequence') from exc
    array = _as_numpy(value, 'input_ids', budget)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ContractError('input_ids must have nonempty shape (batch, length)')
    if array.dtype.kind not in 'iu':
        raise ContractError('input_ids must contain integers')
    return array


def _validate_attention_mask(value, batch, length, budget):
    array = _as_numpy(value, 'attention_mask', budget)
    if array.ndim == 2:
        if array.shape != (batch, length) or array.dtype.kind not in 'biuf':
            raise ContractError('2D attention_mask must be boolean/numeric with shape (batch, length)')
        if not np.isin(array, (0, 1)).all():
            raise ContractError('2D attention_mask must contain only 0 and 1')
    elif array.ndim == 4:
        if (array.shape[0] not in (1, batch) or array.shape[2:] != (length, length)
                or array.dtype.kind not in 'bf'):
            raise ContractError('4D attention_mask must be boolean/float with shape (batch, 1, length, length)')
    else:
        raise ContractError('attention_mask must be 2D padding input or a 4D square mask')
    return array


def _local_tokenizer(value):
    if not isinstance(value, (str, Path)):
        if not callable(getattr(value, 'apply_chat_template', None)):
            raise ContractError('tokenizer must provide apply_chat_template or be a local directory')
        return value
    path = Path(value).expanduser()
    if not path.is_dir():
        raise ContractError('tokenizer path must be an existing local directory')
    transformers = _optional_module('transformers')
    try:
        return transformers.AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    except (OSError, ValueError, TypeError) as exc:
        raise ContractError(f'could not load the local tokenizer: {exc}') from exc


def _template(value):
    if isinstance(value, Path):
        try:
            return value.read_text(encoding='utf-8')
        except (OSError, UnicodeError) as exc:
            raise ContractError(f'could not read the local chat template: {exc}') from exc
    if value is not None and not isinstance(value, str):
        raise ContractError('chat_template must be a Jinja string or local Path')
    return value


def _call_builder(builder, config, inputs_embeds, attention_mask, position_ids):
    parameters: Mapping[str, inspect.Parameter]
    try:
        parameters = inspect.signature(builder).parameters
    except (TypeError, ValueError):
        parameters = {}
    names = set(parameters)
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    embed_name = ('input_embeds' if 'input_embeds' in names and 'inputs_embeds' not in names
                  else 'inputs_embeds')
    kwargs = {'config': config, embed_name: inputs_embeds, 'attention_mask': attention_mask}
    if 'past_key_values' in names:
        kwargs['past_key_values'] = None
    if 'cache_position' in names:
        kwargs['cache_position'] = None
    if 'cache' in names:
        kwargs['cache'] = None
    if position_ids is not None and ('position_ids' in names or accepts_kwargs):
        kwargs['position_ids'] = position_ids
    return builder(**kwargs)


def audit_transformers(policy, *, tokenizer=None, messages=None, input_ids=None,
                       chat_template=None, attention_mask=None, config=None,
                       inputs_embeds=None, position_ids=None, mask_builder=None,
                       pattern='causal', template_options=None, audit_options=None):
    """Run a real or injected Transformers mask builder and audit its output.

    Supply either ``messages`` with a tokenizer object/local directory, or explicit
    ``input_ids``. Chat templates are local Jinja strings or ``Path`` objects;
    tokenizer directories are always loaded with ``local_files_only=True``. The
    default builder is ``transformers.masking_utils.create_causal_mask`` or
    ``create_bidirectional_mask`` and uses dense CPU SDPA inputs. No model is loaded.

    ``mask_builder`` accepts the same keyword boundary for deterministic testing.
    Its return value is a dense CPU boolean/float mask, or ``None`` for an implicit
    relation. An implicit causal relation follows ``config.is_causal`` (defaulting
    to true when absent); the bidirectional builder always means full visibility.
    The result is the existing :class:`AuditResult`, including evidence.
    """
    if pattern not in ('causal', 'bidirectional'):
        raise ContractError('pattern must be causal or bidirectional')
    if (messages is None) == (input_ids is None):
        raise ContractError('supply exactly one of messages or input_ids')
    if template_options is not None and type(template_options) is not dict:
        raise ContractError('template_options must be a dictionary')
    if audit_options is not None and type(audit_options) is not dict:
        raise ContractError('audit_options must be a dictionary')
    options = dict(audit_options or {})
    maximum = positive_int(options.get('max_cells', 1048576), 'max_cells')
    if options.get('backend', 'sdpa') != 'sdpa':
        raise ContractError('Transformers mask-builder auditing supports only the sdpa relation semantics')
    options['backend'] = 'sdpa'

    if messages is not None:
        local_tokenizer = _local_tokenizer(tokenizer)
        supplied_options = dict(template_options or {})
        template_options = {'padding': False, 'truncation': False}
        template_options.update(supplied_options)
        template_options.update(tokenize=True, return_dict=True, return_tensors='pt')
        try:
            encoded = local_tokenizer.apply_chat_template(
                messages, chat_template=_template(chat_template), **template_options)
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(f'local chat template failed: {exc}') from exc
        try:
            input_ids = encoded['input_ids']
            generated_mask = encoded.get('attention_mask')
        except (KeyError, TypeError) as exc:
            raise ContractError('local chat template must return input_ids and attention_mask') from exc
        if attention_mask is None:
            attention_mask = generated_mask

    ids = _input_ids(input_ids, maximum)
    batch, length = ids.shape
    if attention_mask is None:
        attention_mask = np.ones((batch, length), dtype=np.int64)
    _validate_attention_mask(attention_mask, batch, length, maximum)
    if position_ids is not None:
        positions = _as_numpy(position_ids, 'position_ids', maximum)
        if positions.shape != (batch, length) or positions.dtype.kind not in 'iu':
            raise ContractError('position_ids must be integers with shape (batch, length)')

    real_builder = mask_builder is None
    if real_builder:
        transformers = _optional_module('transformers')
        torch = _optional_module('torch')
        try:
            builder = getattr(transformers.masking_utils, f'create_{pattern}_mask')
        except AttributeError as exc:
            raise ContractError('installed Transformers does not provide the requested mask builder') from exc
        if config is None:
            config = transformers.PreTrainedConfig(attn_implementation='sdpa',
                                                   is_causal=pattern == 'causal')
        if inputs_embeds is None:
            inputs_embeds = torch.zeros((batch, length, 1), dtype=torch.float32)
        elif type(inputs_embeds) is np.ndarray:
            inputs_embeds = torch.from_numpy(inputs_embeds)
        if type(attention_mask) is np.ndarray:
            attention_mask = torch.from_numpy(attention_mask)
        if type(position_ids) is np.ndarray:
            position_ids = torch.from_numpy(position_ids)
    else:
        if not callable(mask_builder):
            raise ContractError('mask_builder must be callable')
        builder = mask_builder
        if inputs_embeds is None:
            inputs_embeds = np.zeros((batch, length, 1), dtype=np.float32)

    try:
        embed_shape = tuple(inputs_embeds.shape)
    except (AttributeError, TypeError) as exc:
        raise ContractError('inputs_embeds must have shape (batch, length, hidden)') from exc
    if len(embed_shape) != 3 or embed_shape[:2] != (batch, length) or embed_shape[2] < 1:
        raise ContractError('inputs_embeds must have shape (batch, length, hidden)')

    built = _call_builder(builder, config, inputs_embeds, attention_mask, position_ids)
    mask = _as_numpy(built, 'builder mask', maximum)
    options.setdefault('batch_size', batch)
    options.setdefault('heads', 1)
    if mask is None and pattern == 'causal':
        # Transformers' causal builder delegates to bidirectional masking when
        # config.is_causal is false; a missing attribute defaults to causal.
        # The bidirectional builder always denotes full visibility instead.
        options.setdefault('is_causal', bool(getattr(config, 'is_causal', True)))
    return audit(mask, policy, **options)

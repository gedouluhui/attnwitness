"""Optional Transformers builder integration, with a NumPy-only fake boundary."""
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from attnwitness import AuditResult, ContractError, Policy, Token

ROOT = Path(__file__).resolve().parents[1]
TRANSFORMERS_AVAILABLE = (importlib.util.find_spec('transformers') is not None
                          and importlib.util.find_spec('torch') is not None)


class LocalTokenizer:
    def __init__(self, mask=None):
        self.mask = np.array([[1, 0]]) if mask is None else mask
        self.call = None

    def apply_chat_template(self, messages, **kwargs):
        self.call = (messages, kwargs)
        return {'input_ids': np.array([[10, 11]]), 'attention_mask': self.mask}


class TransformersAdapterTests(unittest.TestCase):
    def setUp(self):
        self.policy = Policy([Token('a', 'doc', 0), Token('b', 'doc', 1)])

    def test_chat_inputs_and_fake_builder_produce_existing_witness_evidence(self):
        tokenizer = LocalTokenizer()
        calls = []

        def broken_builder(**kwargs):
            calls.append(kwargs)
            return np.array([[[[True, True], [True, False]]]], dtype=bool)

        from attnwitness.transformers_adapter import audit_transformers
        result = audit_transformers(self.policy, tokenizer=tokenizer,
            messages=[{'role': 'user', 'content': 'local prompt'}],
            chat_template='{{ messages }}', config=object(), mask_builder=broken_builder)

        self.assertIsInstance(result, AuditResult)
        self.assertEqual(result.status, 'VIOLATION')
        self.assertEqual([(f.category, f.query_id, f.key_id) for f in result.findings],
                         [('forbidden_edge', 'a', 'b'), ('missing_edge', 'b', 'b')])
        self.assertEqual(result.evidence[0]['visible'], [[True, True], [True, False]])
        self.assertEqual(result.evidence[0]['expected'], [[1, -1], [1, 1]])
        self.assertEqual(len(calls), 1)
        self.assertEqual(tuple(calls[0]['inputs_embeds'].shape), (1, 2, 1))
        np.testing.assert_array_equal(calls[0]['attention_mask'], [[1, 0]])
        self.assertEqual(tokenizer.call[1]['chat_template'], '{{ messages }}')
        self.assertEqual(tokenizer.call[1]['return_tensors'], 'pt')
        self.assertTrue(tokenizer.call[1]['return_dict'])

    def test_explicit_four_dimensional_mask_is_audited_without_reencoding(self):
        from attnwitness.transformers_adapter import audit_transformers
        supplied = np.array([[[[True, False], [True, True]]]], dtype=bool)
        calls = []

        def builder(**kwargs):
            calls.append(kwargs)
            return kwargs['attention_mask']

        result = audit_transformers(self.policy, input_ids=np.array([[4, 5]]),
                                    attention_mask=supplied, mask_builder=builder)
        self.assertEqual(result.status, 'PASS')
        self.assertEqual(result.preview['visible'], [[True, False], [True, True]])
        self.assertIs(calls[0]['attention_mask'], supplied)

    def test_default_padding_mask_and_position_ids_reach_the_builder(self):
        from attnwitness.transformers_adapter import audit_transformers
        calls = []

        def builder(**kwargs):
            calls.append(kwargs)
            return np.array([[[[True, False], [True, True]]]], dtype=bool)

        positions = np.array([[0, 1]])
        result = audit_transformers(self.policy, input_ids=[[4, 5]], position_ids=positions,
                                    mask_builder=builder)
        self.assertEqual(result.status, 'PASS')
        np.testing.assert_array_equal(calls[0]['attention_mask'], [[1, 1]])
        self.assertIs(calls[0]['position_ids'], positions)

    def test_none_builder_output_distinguishes_implicit_causal_and_bidirectional(self):
        from attnwitness.transformers_adapter import audit_transformers
        causal = audit_transformers(self.policy, input_ids=[[4, 5]], pattern='causal',
                                    mask_builder=lambda **kwargs: None)
        visible = audit_transformers(self.policy, input_ids=[[4, 5]], pattern='bidirectional',
                                     mask_builder=lambda **kwargs: None)
        self.assertEqual(causal.status, 'PASS')
        self.assertEqual(visible.status, 'VIOLATION')
        self.assertEqual(visible.findings[0].category, 'forbidden_edge')

    def test_numpy_only_injected_none_respects_explicit_config_semantics(self):
        code = '''
import sys
from types import SimpleNamespace
sys.modules["transformers"] = None
from attnwitness import Policy, Token
from attnwitness.transformers_adapter import audit_transformers
policy = Policy([Token("a", "s", 0), Token("b", "s", 1)])
causal = audit_transformers(
    policy, input_ids=[[1, 2]], pattern="causal",
    config=SimpleNamespace(is_causal=False), mask_builder=lambda **kwargs: None,
)
bidirectional_policy = Policy(policy.tokens, mode="bidirectional")
bidirectional = audit_transformers(
    bidirectional_policy, input_ids=[[1, 2]], pattern="bidirectional",
    config=SimpleNamespace(is_causal=True), mask_builder=lambda **kwargs: None,
)
assert causal.status == "VIOLATION", causal.status
assert causal.preview["visible"] == [[True, True], [True, True]]
assert bidirectional.status == "PASS", bidirectional.status
'''
        self.run_python(code)

    def test_invalid_inputs_fail_before_a_builder_runs(self):
        from attnwitness.transformers_adapter import audit_transformers
        calls = []

        def builder(**kwargs):
            calls.append(kwargs)
            return None

        cases = [dict(), dict(messages=[], input_ids=[[1, 2]]),
                 dict(input_ids=np.array([1, 2])), dict(input_ids=np.empty((1, 0), dtype=int)),
                 dict(input_ids=[[1, 2]], pattern='unknown'),
                 dict(input_ids=[[1, 2]], attention_mask=np.array([[1]])),
                 dict(input_ids=[[1, 2]], audit_options={'backend': 'mha'})]
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ContractError):
                audit_transformers(self.policy, mask_builder=builder, **options)
        self.assertEqual(calls, [])

    def test_numpy_only_fake_builder_never_imports_transformers(self):
        code = '''
import sys
sys.modules["transformers"] = None
import numpy as np
from attnwitness import Policy, Token
from attnwitness.transformers_adapter import audit_transformers
result = audit_transformers(
    Policy([Token("a", "s", 0), Token("b", "s", 1)]),
    input_ids=[[1, 2]],
    mask_builder=lambda **kwargs: np.array([[[[True, False], [True, True]]]]),
)
assert result.status == "PASS"
'''
        self.run_python(code)

    def test_missing_optional_extra_is_an_actionable_contract_error(self):
        code = '''
import sys
sys.modules["transformers"] = None
from attnwitness import Policy, Token, ContractError
from attnwitness.transformers_adapter import audit_transformers
try:
    audit_transformers(Policy([Token("a", "s", 0)]), input_ids=[[1]])
except ContractError as exc:
    assert "transformers" in str(exc)
else:
    raise AssertionError("missing optional extra was accepted")
'''
        self.run_python(code)

    @unittest.skipUnless(TRANSFORMERS_AVAILABLE, 'Transformers and PyTorch are not installed')
    def test_real_causal_builder_non_causal_config_cannot_pass_causal_policy(self):
        import torch
        from transformers import PreTrainedConfig
        from transformers.masking_utils import create_causal_mask

        from attnwitness.transformers_adapter import audit_transformers

        config = PreTrainedConfig(attn_implementation='sdpa', is_causal=False)
        embeds = torch.zeros((1, 2, 1))
        attention_mask = torch.ones((1, 2), dtype=torch.int64)
        self.assertIsNone(create_causal_mask(config=config, inputs_embeds=embeds,
                                            attention_mask=attention_mask,
                                            past_key_values=None))

        result = audit_transformers(self.policy, input_ids=[[4, 5]], config=config)

        self.assertEqual(result.status, 'VIOLATION')
        self.assertEqual([(f.category, f.query_id, f.key_id) for f in result.findings],
                         [('forbidden_edge', 'a', 'b')])
        self.assertEqual(result.preview['visible'], [[True, True], [True, True]])

    @unittest.skipUnless(TRANSFORMERS_AVAILABLE, 'Transformers and PyTorch are not installed')
    def test_default_real_causal_builder_explicitly_requests_causal_behavior(self):
        from functools import wraps
        from unittest.mock import patch

        from transformers.masking_utils import create_causal_mask

        from attnwitness.transformers_adapter import audit_transformers

        calls = []
        @wraps(create_causal_mask)
        def tracked(*args, **kwargs):
            calls.append(kwargs)
            return create_causal_mask(*args, **kwargs)

        with patch('transformers.masking_utils.create_causal_mask', tracked):
            result = audit_transformers(self.policy, input_ids=[[4, 5]])

        self.assertEqual(result.status, 'PASS')
        self.assertTrue(getattr(calls[0]['config'], 'is_causal', False))
        self.assertEqual(result.preview['visible'], [[True, False], [True, True]])

    @unittest.skipUnless(TRANSFORMERS_AVAILABLE, 'Transformers and PyTorch are not installed')
    def test_real_bidirectional_builder_ignores_causal_config_for_implicit_mask(self):
        from transformers import PreTrainedConfig

        from attnwitness.transformers_adapter import audit_transformers

        config = PreTrainedConfig(attn_implementation='sdpa', is_causal=True)
        causal_result = audit_transformers(self.policy, input_ids=[[4, 5]],
                                           pattern='bidirectional', config=config)
        bidirectional_policy = Policy(self.policy.tokens, mode='bidirectional')
        bidirectional_result = audit_transformers(bidirectional_policy, input_ids=[[4, 5]],
                                                  pattern='bidirectional', config=config)

        self.assertEqual(causal_result.status, 'VIOLATION')
        self.assertEqual(bidirectional_result.status, 'PASS')
        self.assertEqual(bidirectional_result.preview['visible'], [[True, True], [True, True]])

    @unittest.skipUnless(TRANSFORMERS_AVAILABLE, 'Transformers and PyTorch are not installed')
    def test_real_local_tokenizer_and_transformers_builder_run_offline(self):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import AutoTokenizer, PreTrainedConfig
        from transformers.masking_utils import create_causal_mask

        from attnwitness.transformers_adapter import audit_transformers

        messages = [[{'role': 'user', 'content': 'hello'}],
                    [{'role': 'user', 'content': 'hello world'}]]
        template = "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }} {% endfor %}"
        with tempfile.TemporaryDirectory() as directory:
            backend = Tokenizer(models.WordLevel(
                {'[UNK]': 0, '[PAD]': 1, 'user': 2, 'hello': 3, 'world': 4, ':': 5},
                unk_token='[UNK]'))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
            from transformers import PreTrainedTokenizerFast
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=backend, unk_token='[UNK]', pad_token='[PAD]', chat_template=template)
            tokenizer.save_pretrained(directory)
            local = AutoTokenizer.from_pretrained(directory, local_files_only=True)
            encoded = local.apply_chat_template(messages, return_dict=True, return_tensors='pt',
                                                padding=True, truncation=False)
            config = PreTrainedConfig(attn_implementation='sdpa')
            embeds = torch.zeros((*encoded['input_ids'].shape, 1))
            expected_mask = create_causal_mask(config=config, inputs_embeds=embeds,
                                               attention_mask=encoded['attention_mask'],
                                               past_key_values=None)
            policy = Policy([
                [Token('u0', 'doc', 0), Token('c0', 'doc', 1), Token('h0', 'doc', 2),
                 Token('pad0', 'doc', 3, query_valid=False, key_valid=False)],
                [Token('u1', 'doc', 0), Token('c1', 'doc', 1), Token('h1', 'doc', 2),
                 Token('w1', 'doc', 3)],
            ])
            result = audit_transformers(policy, tokenizer=directory, messages=messages,
                                        chat_template=template, config=config,
                                        template_options={'padding': True})

        self.assertEqual(result.status, 'PASS')
        self.assertEqual(result.coverage['batch_size'], 2)
        self.assertEqual(result.coverage['length'], 4)
        self.assertEqual(result.preview['visible'], expected_mask[0, 0].numpy().tolist())
        self.assertFalse(result.preview['visible'][0][3])

    def run_python(self, code):
        env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), PYTHONIOENCODING='utf-8')
        result = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True,
                                text=True, encoding='utf-8', timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()

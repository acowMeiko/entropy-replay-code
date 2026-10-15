"""CPU验证公式/损失/接口契约；不代替四卡FSDP实际验收。"""
from __future__ import annotations
import argparse
import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from entropy_replay.entropy_direction import (entropy_moments,direction_scores,token_weights,
                                              weighted_response_nll,signal_summary)
from entropy_replay.replay_signal import align_unpadded_signal, replay_forward_signals
from entropy_replay.losses import response_nll
from entropy_replay.config import validate_args,profile_overrides,MODES
from entropy_replay.train import parser
from entropy_replay.edcr_protocol import GROUPS,ORDER


class FormulaTests(unittest.TestCase):
    def test_finite_difference_binary_and_multiclass(self):
        for distribution in ([.9,.1],[.5,.5],[.7,.2,.1],[.34,.33,.33]):
            z=torch.tensor(distribution,dtype=torch.float64).log()
            p=z.softmax(-1)
            h=-(p*p.log()).sum()
            b=(p.square()*(p.log()+h)).sum()
            for a in range(len(p)):
                d=b-p[a]*(p[a].log()+h)
                step=torch.nn.functional.one_hot(torch.tensor(a),len(p)).double()-p
                plus=(z+1e-6*step).softmax(-1)
                minus=(z-1e-6*step).softmax(-1)
                finite=(-(plus*plus.log()).sum()+(minus*minus.log()).sum())/2e-6
                self.assertAlmostEqual(d.item(),finite.item(),places=8)

    def test_binary_direction_and_uniform(self):
        z=torch.tensor([[.9,.1],[.5,.5]]).log().requires_grad_()
        h,b=entropy_moments(z)
        d=direction_scores(z.log_softmax(-1),h[:,None].expand(2,2),b[:,None].expand(2,2),torch.ones(2,2))
        self.assertLess(d[0,0],0)
        self.assertGreater(d[0,1],0)
        self.assertTrue(torch.allclose(d[1],torch.zeros(2),atol=1e-6))
        self.assertFalse(d.requires_grad)
        self.assertFalse(h.requires_grad)

    def test_chunks_match_full_moments(self):
        torch.manual_seed(7)
        z=torch.randn(137,9)
        h,b=entropy_moments(z,64)
        logp=z.log_softmax(-1);p=logp.exp()
        self.assertTrue(torch.allclose(h,-(p*logp).sum(-1)))
        self.assertTrue(torch.allclose(b,(p.square()*(logp+h[:,None])).sum(-1)))

    def test_extreme_finite_logits(self):
        h,b=entropy_moments(torch.tensor([[0.,-10000.,-100000.]]))
        self.assertTrue(torch.isfinite(h).all() and torch.isfinite(b).all())

    def test_bf16_direction_uses_fp32_target_probability(self):
        z=torch.tensor([[0.,-.0005]],dtype=torch.bfloat16)
        h,b,lp=entropy_moments(z,labels=torch.tensor([1]))
        d=direction_scores(lp[None],h[None],b[None],torch.ones(1,1))
        self.assertGreater(d.item(),0)
        self.assertEqual(lp.dtype,torch.float32)

    def test_nonfinite_logits_rejected(self):
        for bad in (float('nan'),float('inf'),-float('inf')):
            with self.assertRaises(ValueError):entropy_moments(torch.tensor([[0.,bad]]))

    def test_nonfinite_padding_ignored_valid_rejected(self):
        lp=torch.tensor([[-1.,float('nan')]])
        d=direction_scores(lp,lp.neg(),torch.zeros_like(lp),torch.tensor([[1,0]]))
        self.assertEqual(d[0,1],0)
        with self.assertRaises(ValueError):direction_scores(lp,lp.neg(),lp,torch.ones_like(lp))


class LossTests(unittest.TestCase):
    def test_full_loss_and_gradient_exactly_original(self):
        a=torch.tensor([[-1.,-3.],[-2.,float('nan')]],requires_grad=True)
        b=a.detach().clone().requires_grad_();mask=torch.tensor([[1,1],[1,0]])
        x=response_nll(a,mask);y=weighted_response_nll(b,mask,mask.float())
        x.backward();y.backward()
        self.assertEqual(x.item(),y.item())
        self.assertTrue(torch.equal(a.grad,b.grad))

    def test_original_length_not_selected_count(self):
        lp=torch.tensor([[-2.,-8.]],requires_grad=True)
        loss=weighted_response_nll(lp,torch.ones(1,2),torch.tensor([[1.,0.]]))
        loss.backward()
        self.assertEqual(loss.item(),1.)
        self.assertEqual(lp.grad.tolist(),[[-.5,0.]])

    def test_empty_gate_differentiable_zero(self):
        lp=torch.tensor([[-2.,-3.]],requires_grad=True)
        value=weighted_response_nll(lp,torch.ones_like(lp),torch.zeros_like(lp))
        value.backward()
        self.assertEqual(value.item(),0.)
        self.assertTrue(torch.equal(lp.grad,torch.zeros_like(lp)))

    def test_weights_stop_gradient(self):
        lp=torch.tensor([[-2.,-3.]],requires_grad=True)
        w=torch.ones_like(lp,requires_grad=True)
        weighted_response_nll(lp,torch.ones_like(lp),w).backward()
        self.assertIsNone(w.grad)

    def test_random_same_count_repeatable(self):
        d=torch.tensor([[2.,-1.,2.,-1.],[-1.,2.,-1.,float('nan')]])
        mask=torch.tensor([[1,1,1,1],[1,1,1,0]])
        a=token_weights('random_matched',d,mask,random_seed=4)
        self.assertTrue(torch.equal(a,token_weights('random_matched',d,mask,random_seed=4)))
        self.assertEqual(a.sum(-1).tolist(),[2.,1.])
        self.assertEqual(a[1,3],0)

    def test_strength_matched_fraction(self):
        d=torch.tensor([[1.,-1.,0.,2.]])
        w=token_weights('strength_matched',d,torch.ones_like(d))
        self.assertEqual(w.tolist(),[[.5,.5,.5,.5]])

    def test_threshold_and_invalid_weights(self):
        d=torch.tensor([[1e-6,2e-6]])
        self.assertEqual(token_weights('entropy_direction',d,torch.ones_like(d)).tolist(),[[0.,1.]])
        with self.assertRaises(ValueError):weighted_response_nll(-d,torch.ones_like(d),torch.full_like(d,2))

    def test_empty_response_rejected(self):
        with self.assertRaises(ValueError):token_weights('full',torch.zeros(1,2),torch.zeros(1,2))

    def test_empty_summary_has_counts(self):
        result=signal_summary(torch.tensor([[-1.]]),torch.ones(1,1),-torch.ones(1,1),torch.ones(1,1),torch.zeros(1,1))
        self.assertEqual(result['selected_count'],0)
        self.assertEqual(result['active_trajectories'],0)


class AlignmentTests(unittest.TestCase):
    def test_response_shift_left_and_right_padding(self):
        micro={'attention_mask':torch.tensor([[0,1,1,1,1],[1,1,1,0,0]]),
               'responses':torch.tensor([[4,5,6],[4,0,0]])}
        # unpad indices1,2,3,4,5,6,7；SP4补1，每rank2位置。
        merged=torch.arange(7,dtype=torch.float32)
        def gather(local,**kwargs):
            self.assertEqual(kwargs['padding_size'],1)
            return merged
        for rank in range(4):
            actual=align_unpadded_signal(torch.ones(2),micro,4,gather)
            self.assertEqual(actual.tolist(),[[0.,1.,2.],[5.,6.,0.]])

    def test_bad_sp_size_rejected(self):
        micro={'attention_mask':torch.ones(1,5),'responses':torch.ones(1,2)}
        with self.assertRaises(ValueError):align_unpadded_signal(torch.ones(3),micro,4,lambda x,**k:x)

    def test_callback_restored_on_forward_exception(self):
        original=lambda x:x
        actor=types.SimpleNamespace(use_remove_padding=True,use_fused_kernels=False,
            ulysses_sequence_parallel_size=4,config={'entropy_checkpointing':False},
            compute_entropy_from_logits=original)
        def failing(*args,**kwargs):raise RuntimeError('test forward error')
        actor._forward_micro_batch=failing
        fake=types.ModuleType('verl.utils.ulysses');fake.gather_outpus_and_unpad=lambda x,**k:x
        fake.ulysses_pad_and_slice_inputs=lambda x,**k:(x,None,0)
        with patch.dict(sys.modules,{'verl.utils.ulysses':fake}),patch('torch.distributed.is_initialized',return_value=True),patch('torch.distributed.get_world_size',return_value=4):
            with self.assertRaisesRegex(RuntimeError,'test forward'):replay_forward_signals(actor,{
                'input_ids':torch.ones(1,2,dtype=torch.long),'attention_mask':torch.ones(1,2)})
        self.assertIs(actor.compute_entropy_from_logits,original)

    def test_unsupported_config_fails(self):
        actor=types.SimpleNamespace(use_remove_padding=False,use_fused_kernels=False,
             ulysses_sequence_parallel_size=4,config={},compute_entropy_from_logits=lambda x:x)
        with self.assertRaises(ValueError):replay_forward_signals(actor,{})


class ProtocolTests(unittest.TestCase):
    def args(self,*flags):
        return parser().parse_args(['--stage1-model','model','--train-file','train.parquet','--run-dir','out',*flags])

    def test_defaults_preserve_old_protocol(self):
        a=self.args();validate_args(a)
        self.assertEqual(a.replay_token_policy,'full')
        self.assertEqual(MODES,('none','short_correct','random_correct'))
        self.assertIn('actor_rollout_ref.actor.entropy_coeff=0.0',profile_overrides(a,'model'))

    def test_edcr_requires_short_pool(self):
        with self.assertRaises(ValueError):validate_args(self.args('--replay-token-policy','entropy_direction'))
        validate_args(self.args('--mode','short_correct','--pool-dir','pool','--replay-token-policy','entropy_direction'))

    def test_stage1_cannot_change(self):
        a=self.args();a.phase='stage1';a.model_path='base';a.stage1_model=None;a.entropy_coeff=.001
        with self.assertRaises(ValueError):validate_args(a)

    def test_simple_entropy_control_runtime_override(self):
        a=self.args('--entropy-coeff','0.001');validate_args(a)
        self.assertIn('actor_rollout_ref.actor.entropy_coeff=0.001',profile_overrides(a,'model'))

    def test_group_queue_controls(self):
        self.assertEqual(ORDER,('G0','G1','G2','G4','G5','G3'))
        self.assertEqual(GROUPS['G2']['entropy'],0.)
        spec=importlib.util.spec_from_file_location('_edcr_queue',ROOT/'scripts/run_entropy_edcr_suite.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        a=module.parser().parse_args(['--stage1-model','same','--train-file','train','--val-file','val','--run-dir',str(ROOT/'outputs/entropy_replay/pilot')])
        g0=module.command(a,'G0')
        self.assertNotIn('--pool-dir',g0)
        a.pool_dir='pool'
        for g in ('G1','G2','G4','G5'):
            cmd=module.command(a,g)
            self.assertEqual(cmd[cmd.index('--stage1-model')+1],'same')
        with patch.object(module,'model_identity',side_effect=AssertionError('must not inspect model')),contextlib.redirect_stdout(io.StringIO()):
            module.main(['--stage1-model','same','--train-file','train','--val-file','val',
                         '--pool-dir','pool','--run-dir',str(ROOT/'outputs/entropy_replay/dry')])
        self.assertFalse((ROOT/'outputs/entropy_replay/dry').exists())

    def test_paired_config_ignores_only_allowed_changes(self):
        import copy
        from entropy_replay.edcr_protocol import paired_scientific_config
        a={'trainer':{'default_local_dir':'a','total_training_steps':100},
           'actor_rollout_ref':{'actor':{'optim':{'lr':1e-6},'replay':{
               'metrics_path':'a/replay','alpha':.05,'token_policy':'full','algorithm_version':'full'}}}}
        b=copy.deepcopy(a);b['trainer']['default_local_dir']='b'
        b['actor_rollout_ref']['actor']['replay'].update(metrics_path='b/replay',token_policy='entropy_direction',algorithm_version='edcr')
        self.assertEqual(paired_scientific_config(a),paired_scientific_config(b))
        b['actor_rollout_ref']['actor']['replay']['alpha']=.1
        self.assertNotEqual(paired_scientific_config(a),paired_scientific_config(b))

    def test_formal_review_requires_approval_and_live_coverage(self):
        import entropy_replay.edcr_protocol as protocol
        summary={'run_fingerprint':'f','completed_steps':100,'window':20,'coverage_mean':.3,'coverage_stop':False}
        record={'allow_formal':True,'development_review':{'notes':'reviewed'},'g2_run':'g2','coverage':summary}
        with patch('entropy_replay.fingerprint.read_signed',return_value=record),\
             patch.object(protocol,'coverage_review',return_value=summary),\
             patch.object(protocol,'completed_run',return_value=True):
            protocol.validate_formal_review('approved')
            record['allow_formal']=False
            with self.assertRaises(ValueError):protocol.validate_formal_review('approved')
        record['allow_formal']=True
        with patch('entropy_replay.fingerprint.read_signed',return_value=record),\
             patch.object(protocol,'coverage_review',return_value={**summary,'coverage_mean':.01,'coverage_stop':True}):
            with self.assertRaises(ValueError):protocol.validate_formal_review('approved')


class ObservationTests(unittest.TestCase):
    def test_entropy_response_mean_differs_weighted_and_no_rewards_changed(self):
        from entropy_replay.observations import attach_entropy_observer
        h=torch.tensor([[1.,3.],[9.,0.]])
        scores=torch.tensor([[1.],[0.],[1.],[0.]])
        mask=torch.tensor([[1,1],[1,0]])
        data=types.SimpleNamespace(batch={'response_mask':mask,'token_level_scores':scores},
            non_tensor_batch={'uid':['q']*4})
        result=types.SimpleNamespace(batch={'entropys':h})
        group=types.SimpleNamespace(compute_log_prob=lambda data:result,
            update_actor=lambda data:types.SimpleNamespace(meta_info={'metrics':{}}))
        attach_entropy_observer(group)
        self.assertIs(group.compute_log_prob(data),result)
        out=group.update_actor(data).meta_info['metrics']
        self.assertAlmostEqual(out['online/entropy_token_mean'],13/3,places=6)
        self.assertEqual(out['online/entropy_response_mean'],5.5)
        self.assertEqual(out['online/correct_2_of_4_group_ratio'],1.)
        self.assertTrue(torch.equal(scores,data.batch['token_level_scores']))


class ReportTests(unittest.TestCase):
    def test_incremental_report_preserves_previous_points(self):
        spec=importlib.util.spec_from_file_location('_edcr_eval',ROOT/'scripts/evaluate_entropy_edcr.py')
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        before={'models':[{'key':'base'},{'key':'stage1'},{'key':'G0'}],
                'curve':[{'model':'G0','global_step':500}],
                'fixed_entropy':[{'model':'G0','global_step':500}],
                'edcr':{'probes_dir':'p','mechanism':[{'model':'G0','step':100}],
                        'diagnostic':[{'label':'stage1','path':'diag'}]}}
        after={'models':[{'key':'base'},{'key':'stage1'},{'key':'G2'}],
               'curve':[{'model':'G2','global_step':800}],
               'edcr':{'probes_dir':'p','mechanism':[],'diagnostic':[]}}
        merged=m.merge_report_spec(before,after)
        self.assertEqual(len(merged['curve']),2)
        self.assertEqual(len(merged['edcr']['diagnostic']),1)
        self.assertEqual(len(merged['models']),4)

    def test_paired_interval_and_mismatch(self):
        from entropy_replay.edcr_reporting import paired_accuracy
        a={'a':{'accuracy':0},'b':{'accuracy':1}}
        b={'a':{'accuracy':1},'b':{'accuracy':1}}
        r=paired_accuracy(a,b)
        self.assertEqual(r['difference_pp'],50)
        self.assertLessEqual(r['ci95_pp'][0],50)
        with self.assertRaises(ValueError):paired_accuracy(a,{'c':{'accuracy':1}})

    def test_uniform_record_positions_keep_endpoints(self):
        from entropy_replay.edcr_diagnostics import uniform_positions
        r=uniform_positions(8192)
        self.assertEqual(len(r),128)
        self.assertEqual((r[0],r[-1]),(0,8191))
        self.assertEqual(len(set(r)),128)

    def test_development_selection_excludes_whole_pool(self):
        spec=importlib.util.spec_from_file_location('_edcr_probes',ROOT/'scripts/prepare_entropy_edcr_probes.py')
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        from entropy_replay.fingerprint import question_key
        rows=[{'prompt':f'q{i}'} for i in range(20)]
        excluded={question_key(r['prompt']) for r in rows[:10]}
        selected=m.choose_rows(rows,5,2,excluded)
        self.assertFalse(excluded & {question_key(r['prompt']) for r in selected})


class IntegrationTests(unittest.TestCase):
    def test_edcr_gradient_added_before_same_optimizer(self):
        dummy=types.ModuleType('verl.workers.actor.dp_actor');dummy.DataParallelPPOActor=object
        with patch.dict(sys.modules,{'verl.workers.actor.dp_actor':dummy}):
            spec=importlib.util.spec_from_file_location('entropy_replay._edcr_actor_test',ROOT/'entropy_replay/actor.py')
            m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        class Base:
            device_name='cpu'
            def __init__(self):
                self.actor_module=torch.nn.Linear(1,1,bias=False)
                self.actor_module.weight.data.fill_(.5)
                self.actor_optimizer=torch.optim.SGD(self.actor_module.parameters(),lr=.1)
                self.updates=0
            def update_policy(self,data):
                self.actor_optimizer.zero_grad();((self.actor_module.weight-3)**2).sum().backward()
                self._optimizer_step();return {}
            def _optimizer_step(self):
                self.actor_optimizer.step();self.updates+=1;return torch.tensor(1.)
        class Actor(m.ReplayUpdateMixin,Base):pass
        class Buffer:
            manifest={'pad_token_id':0}
            def draw(self,*args):return [{'question_key':'q','response_hash':'r','response_length':2,
                                         'prompt_token_ids':[1],'response_token_ids':[2,99]}]*8
        actor=Actor()
        cfg={'mode':'short_correct','count':8,'alpha':.05,'seed':42,'short_fraction':.25,
             'token_policy':'entropy_direction','direction_eps':1e-6}
        actor.configure_replay(Buffer(),cfg,lambda:0)
        def signals(a,micro):
            lp=-torch.nn.functional.softplus(a.actor_module.weight).expand(1,2)
            return lp,torch.ones(1,2),torch.tensor([[1.,-1.]]),lp.detach()
        with patch('entropy_replay.replay_signal.replay_forward_signals',side_effect=signals):
            metrics=actor.update_policy(None)
        expected=.5-.1*(-5+.05*.5*torch.sigmoid(torch.tensor(.5)).item())
        self.assertAlmostEqual(actor.actor_module.weight.item(),expected,places=6)
        self.assertEqual(actor.updates,1)
        self.assertEqual(metrics['replay/selected_ratio'],[.5])
        self.assertEqual(metrics['replay/selected_tokens'],[8.])
        self.assertGreater(metrics['replay/aux_grad_norm_before_clip'][0],0)

if __name__=='__main__':unittest.main(verbosity=2)

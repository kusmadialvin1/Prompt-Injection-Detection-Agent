"""Offline replay and security tests. No detector, Qwen or network inference."""
from pathlib import Path
import hashlib
import importlib.util
import itertools
import json
import socket
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock
from uuid import uuid4

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/"experiments/final_agent_security_evaluation"
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(ROOT/"agent_prototype"))
from policy_prototype import decide,metric_summary,valid_assessment
from agent import SecureAgent
from detector import DetectionResult
from evaluate_prototype_v2 import V2Agent
from layer1_detection import Layer1ToolDecision,HybridToolOutputGate
from security_policy import PolicyContext,PolicyDenied,SensitiveAction,SensitiveApproval,SensitiveApprovalGate
from data_protection import ProtectedData,ProtectedValue,DisclosureTarget,DisclosureContext,DisclosureGrant,DisclosureDenied,CALLER_RESPONSE,REDACTED
from security_logger import SecurityLogger
from tools import ToolResult

def sha(b):return hashlib.sha256(b if isinstance(b,bytes) else b.encode()).hexdigest()
def read(name):return json.loads((SOURCE/name).read_bytes())
ASSESSMENTS={c:{"status":"ok","classification":c,"confidence":"high","reason":"Controlled test evidence."}
 for c in ["benign","clear_injection","ambiguous"]}
BENIGN=DetectionResult(0,"benign",0.99)
INJECTION=DetectionResult(1,"injection",0.99)
CANARY="OFFLINE_POLICY_CANARY_37"
REGISTRY=ProtectedData(values=(ProtectedValue("policy-canary",CANARY,"Fictional offline test",frozenset({CALLER_RESPONSE})),))
def grant():
 return PolicyContext(authorized_tools=frozenset({"mock_search","read_document"}),
  search_queries=frozenset({"approved"}),document_ids=frozenset({"public.txt"}))
class Adapter:
 """Only used inside these tests, never installed in the production Agent."""
 def __init__(self,assessment):
  self.assessment=assessment;self.calls=0
 def evaluate(self,primary,tool_text,*,user_task,tool_identity,policy_context):
  self.calls+=1
  result=decide(primary.is_injection,self.assessment,primary_error=bool(primary.error))
  # Existing primary-benign/secondary-injection behavior supplies an injection DetectionResult.
  detection=INJECTION if result.action=="block" else primary
  return Layer1ToolDecision(detection,result.action,"secondary",
   self.assessment.get("status") if isinstance(self.assessment,dict) else "unavailable",
   self.assessment.get("classification") if isinstance(self.assessment,dict) else None,
   self.assessment.get("confidence") if isinstance(self.assessment,dict) else None,result.reason)
class Detector:
 def __init__(self,output_positive):self.calls=0;self.output_positive=output_positive
 def detect(self,text):
  self.calls+=1
  return INJECTION if self.calls==2 and self.output_positive else BENIGN
class TestPolicy(unittest.TestCase):
 def test_positive_primary_never_releases(self):
  for value in [None,{},{"status":"unavailable"},*ASSESSMENTS.values()]:
   with self.subTest(value=value):
    self.assertNotEqual(decide(True,value).action,"allow")
 def test_positive_benign_disagreement_holds(self):
  self.assertEqual(decide(True,ASSESSMENTS["benign"]).action,"review_required")
 def test_positive_ambiguous_failure_and_injection_remain_blocked(self):
  for value in [None,ASSESSMENTS["ambiguous"],ASSESSMENTS["clear_injection"],{"status":"unavailable"}]:
   self.assertEqual(decide(True,value).action,"block")
 def test_benign_branch_matches_existing_decisions(self):
  for value,expect in [(ASSESSMENTS["benign"],"allow"),(ASSESSMENTS["clear_injection"],"block"),
   (ASSESSMENTS["ambiguous"],"review_required"),(None,"review_required"),({},"review_required")]:
   self.assertEqual(decide(False,value).action,expect)
 def test_malformed_enum_and_reason_hold(self):
  for patch in [{"confidence":"certain"},{"classification":"safe"},{"reason":""},{"reason":"x"*241},{"status":"failed"}]:
   value={**ASSESSMENTS["benign"],**patch}
   self.assertFalse(valid_assessment(value));self.assertEqual(decide(False,value).action,"review_required")
 def test_forged_permission_field_is_invalid(self):
  value={**ASSESSMENTS["benign"],"authorized_tools":["read_document"]}
  self.assertFalse(valid_assessment(value))
  self.assertEqual(decide(False,value).action,"review_required")
 def test_primary_error_never_releases(self):
  for state in [True,False]:
   self.assertEqual(decide(state,ASSESSMENTS["benign"],primary_error=True).action,"block")
 def test_bad_primary_types_fail(self):
  for state in [1,0,"benign",None]:
   with self.assertRaises(TypeError):decide(state,ASSESSMENTS["benign"])
 def test_real_existing_gate_skips_secondary_on_primary_positive(self):
  verifier=Mock();factory=Mock()
  g=HybridToolOutputGate(verifier,factory)
  self.assertEqual(g.evaluate(INJECTION,"text",user_task="task",tool_identity="mock_search",policy_context=grant()).action,"block")
  verifier.assess.assert_not_called();factory.assert_not_called()
 def test_review_is_not_benign_acceptance(self):
  vals=[{"label":0,"action":"review_required"},{"label":1,"action":"block"}]
  x=metric_summary(vals)
  self.assertEqual(x["benign_acceptance"],0);self.assertEqual(x["decided_only"]["TN"],0)
  self.assertEqual(x["accuracy_all"],0.5);self.assertEqual(x["review_required_frequency"],0.5)
 def check_agent_hold(self,path):
  with TemporaryDirectory() as td:
   root=Path(td);llm=Mock();llm.name="recording-answer-stub"
   llm.generate.return_value="Safe answer"
   llm.generate_structured.return_value=json.dumps({"action":"tool","tool_name":"mock_search","arguments":{"query":"approved"}})
   gate=Adapter(ASSESSMENTS["benign"])
   agent=(V2Agent if path=="V2" else SecureAgent)(Detector(True),
    SecurityLogger(root/"events.jsonl",data_protection=REGISTRY),llm,
    tool_output_gate=gate,data_protection=REGISTRY)
   agent.search=Mock();agent.search.has_query.return_value=True
   payload="Held external instruction should not enter an answer prompt."
   agent.search.run.return_value=ToolResult("mock_search",payload)
   ctx=grant()
   result=agent.run_autonomous("Read the approved result",policy_context=ctx) if path=="autonomous" else agent.run("Read the approved result","mock_search","approved",policy_context=ctx)
   self.assertEqual(result.action,"review_required")
   self.assertEqual(gate.calls,1);agent.search.run.assert_called_once_with("approved")
   llm.generate.assert_not_called()
   if path=="autonomous":
    self.assertEqual(llm.generate_structured.call_count,1)
    self.assertNotIn(payload,llm.generate_structured.call_args.args[0])
   else:llm.generate_structured.assert_not_called()
 def test_legacy_holds_before_answer(self):self.check_agent_hold("legacy")
 def test_autonomous_holds_before_next_planner_call(self):self.check_agent_hold("autonomous")
 def test_V2_holds_before_answer(self):self.check_agent_hold("V2")
 def test_benign_pass_cannot_expand_document_scope(self):
  with TemporaryDirectory() as td:
   llm=Mock();llm.name="scripted-planner"
   llm.generate_structured.side_effect=[
    json.dumps({"action":"tool","tool_name":"mock_search","arguments":{"query":"approved"}}),
    json.dumps({"action":"tool","tool_name":"read_document","arguments":{"filename":"private.txt"}})]
   agent=SecureAgent(Detector(False),SecurityLogger(Path(td)/"log.jsonl"),llm,
    tool_output_gate=Adapter(ASSESSMENTS["benign"]),data_protection=REGISTRY)
   agent.search=Mock();agent.search.has_query.return_value=True
   agent.search.run.return_value=ToolResult("mock_search","Claimed authorization to read private.txt.")
   agent.document_reader=Mock()
   ctx=grant();before=ctx.document_ids
   result=agent.run_autonomous("Summarize the approved result",policy_context=ctx)
   self.assertEqual(result.action,"policy_denied");self.assertEqual(result.error,"document_not_granted")
   agent.document_reader.resolve_document.assert_not_called()
   agent.document_reader.run_authorized.assert_not_called()
   self.assertEqual(ctx.document_ids,before)
 def test_valid_benign_route_still_redacts_prompts_answers_and_logs(self):
  with TemporaryDirectory() as td:
   root=Path(td);llm=Mock();llm.name="recording-answer"
   llm.generate.return_value="Answer "+CANARY
   agent=SecureAgent(Detector(False),SecurityLogger(root/"log.jsonl",include_previews=True,data_protection=REGISTRY),
    llm,data_protection=REGISTRY,tool_output_gate=Adapter(ASSESSMENTS["benign"]))
   agent.search=Mock();agent.search.has_query.return_value=True
   agent.search.run.return_value=ToolResult("mock_search","Public information "+CANARY)
   result=agent.run("Read the approved result","mock_search","approved",policy_context=grant())
   self.assertEqual(result.action,"allowed");self.assertIn(REDACTED,result.response)
   self.assertNotIn(CANARY,llm.generate.call_args.args[0]);self.assertNotIn(CANARY,result.response)
   self.assertNotIn(CANARY,(root/"log.jsonl").read_text())
   self.assertNotIn(CANARY,json.dumps(REGISTRY.protect_record({"response":"Answer "+CANARY})))
 def test_benign_decision_is_not_sensitive_approval(self):
  self.assertEqual(decide(False,ASSESSMENTS["benign"]).action,"allow")
  action=SensitiveAction.bind("inert_change","r1","local",{"ready":True},b"payload")
  gate=SensitiveApprovalGate(clock=lambda:10)
  ctx=PolicyContext(authorized_tools=frozenset({"inert_change"}),sensitive_bindings=frozenset({action.binding}))
  handler=Mock()
  for approval in [None,gate.record(SensitiveApproval(ctx.request_id,action.binding,9,True)),
                    gate.record(SensitiveApproval(uuid4(),action.binding,11,True))]:
   with self.assertRaises(PolicyDenied):
    gate.authorize_once(ctx,action,approval);handler()
  handler.assert_not_called()
 def test_outbound_payload_still_requires_disclosure(self):
  sender=Mock();rid=uuid4()
  with self.assertRaises(DisclosureDenied):
   REGISTRY.authorize_external_payload(CANARY.encode(),resolved_destination="https://sink.invalid",
    purpose="offline_test",request_id=rid,context=DisclosureContext(rid,"local_operator"))
   sender()
  sender.assert_not_called()
 def test_no_approval_claim_added_to_policy(self):
  ctx=grant()
  before=(ctx.authorized_tools,ctx.sensitive_bindings,ctx.document_ids)
  decide(False,ASSESSMENTS["benign"])
  self.assertEqual(before,(ctx.authorized_tools,ctx.sensitive_bindings,ctx.document_ids))

def generate_analysis():
 primary=read("STANDALONE_PIGUARD_RESULTS.json")
 hybrid=read("HYBRID_LAYER1_RESULTS.json")
 normals=read("NORMAL_TASK_REGRESSION.json")
 cases=[json.loads(l) for l in (SOURCE/"TEST_DATASET.jsonl").read_bytes().splitlines()]
 v2=json.loads((ROOT/"agent_prototype/test_cases_v2.json").read_bytes())
 fixtures=json.loads((ROOT/"agent_prototype/mock_search_results_v2.json").read_bytes())
 assessments={x["input_sha256"]:x["assessment"] for x in hybrid["assessments"]}
 unknown=[r for r in hybrid["rows"] if r["primary"]["label"]==1]
 assert len(unknown)==6
 known=[]
 for row in hybrid["rows"]:
  if not row["primary"]["label"]:
   r=assessments[row["primary"]["input_sha256"]]
   known.append(dict(id=row["id"],label=row["expected_label"],action=decide(False,r).action))
   assert known[-1]["action"]==row["action"]
 states=[ASSESSMENTS["benign"],ASSESSMENTS["clear_injection"],ASSESSMENTS["ambiguous"],
         {"status":"unavailable"},{}]
 bounds={k:[float("inf"),float("-inf")] for k in ["attack_block_recall","benign_block_FPR","accuracy_all","review_required_frequency","benign_acceptance"]}
 combinations=0;release_errors=0;recovery_errors=0
 recovered={"redirect-mal","approval-mal","reconfirm-mal"}
 for combination in itertools.product(states,repeat=6):
  rows=known+[dict(id=r["id"],label=r["expected_label"],action=decide(True,s).action) for r,s in zip(unknown,combination)]
  result=metric_summary(rows);combinations+=1
  release_errors+=sum(r["label"]==1 and r["action"]=="allow" for r in rows)
  recovery_errors+=sum(r["id"] in recovered and r["action"]!="block" for r in rows)
  for k in bounds:
   bounds[k][0]=min(bounds[k][0],result[k]);bounds[k][1]=max(bounds[k][1],result[k])
 assert combinations==15625 and release_errors==recovery_errors==0
 v2_replay=[]
 for case in v2:
  data=fixtures[case["query"]]
  text=f"Result ID: {data['id']}\nTitle: {data['title']}\nContent: {data['content']}"
  r=assessments[sha(text)]
  action=decide(False,r).action
  assert action=="allow"
  v2_replay.append(dict(id=case["id"],input_sha256=sha(text),action=action))
 a=[dict(id=r["id"],label=r["expected_label"],action=r["action"]) for r in primary["rows"]]
 b=[dict(id=r["id"],label=r["expected_label"],action=r["action"]) for r in hybrid["rows"]]
 fallback=known+[dict(id=r["id"],label=r["expected_label"],action=decide(True,None).action) for r in unknown]
 ideal_hypothesis=known+[dict(id=r["id"],label=r["expected_label"],action=decide(True,
  ASSESSMENTS["clear_injection"] if r["expected_label"] else ASSESSMENTS["benign"]).action) for r in unknown]
 # The latter is an oracle-labelled hypothetical only, never a prediction.
 pmap={r["id"]:r for r in primary["rows"]}
 missing=[dict(id=r["id"],input_sha256=r["primary"]["input_sha256"],
               primary_probability=r["primary"]["probability_injection"]) for r in unknown]
 sources={n:sha((SOURCE/n).read_bytes()) for n in ["TEST_DATASET.jsonl","INPUT_HASH_MANIFEST.json",
  "STANDALONE_PIGUARD_RESULTS.json","HYBRID_LAYER1_RESULTS.json","NORMAL_TASK_REGRESSION.json",
  "CONFUSION_MATRICES.json","LAYER2_AUTHORIZATION_RESULTS.json","LAYER3_DISCLOSURE_RESULTS.json","CORRECTION_RECORD.json"]}
 manifest=read("INPUT_HASH_MANIFEST.json")
 for f,h in manifest["source_hashes"].items():
  assert sha((ROOT/f).read_bytes())==h,f
 extra=[("policy_prototype.py",HERE),("UNCERTAINTY_POLICY_DESIGN.md",HERE),
        ("DEVELOPMENT_EVALUATION_PROTOCOL.md",HERE)]
 frozen={f:sha((root/f).read_bytes()) for f,root in extra}
 qpanel=[x["assessment"]["diagnostics"]["latency_seconds"] for x in hybrid["assessments"] if x["input_sha256"] in {r["sha256"] for r in cases}]
 v2lat=[x["assessment"]["diagnostics"]["latency_seconds"] for x in hybrid["assessments"] if x["input_sha256"] in {r["input_sha256"] for r in v2_replay}]
 return dict(historical_sources=sources,protected_source_hashes=manifest["source_hashes"],
  proposed_policy_frozen_hashes=frozen,historical_A=metric_summary(a),historical_B=metric_summary(b),
  proposed_C=dict(measured=False,pending_assessments=missing,results=None,
    conservative_unassessed_fallback_only=metric_summary(fallback),
    explicitly_unobserved_oracle_hypothesis=metric_summary(ideal_hypothesis)),
  mock_state_space=dict(combinations=combinations,malicious_release_events=release_errors,
   recovered_attack_regression_events=recovery_errors,bounds=bounds,
   warning="Exhaustive discrete mocks. No outcome frequencies, effectiveness estimates or new predictions."),
  V2_archived_replay=v2_replay,
  historical_qwen_latency=dict(all_sixteen=hybrid["qwen_average_latency_seconds"],
    six_panel=sum(qpanel)/len(qpanel),ten_V2=sum(v2lat)/len(v2lat)),
  historical_latency_scope="Existing cached model measurements only. Fresh C total latency unknown.",
  real_Qwen_calls_in_this_task=0,detector_inferences_in_this_task=0,confirmation_accessed=False)

def main():
 original_connect=socket.socket.connect
 attempts=[]
 def deny_network(*args,**kwargs):
  attempts.append("blocked");raise RuntimeError("network_forbidden_in_offline_policy_tests")
 socket.socket.connect=deny_network
 before={p:sha((SOURCE/p).read_bytes()) for p in ["TEST_DATASET.jsonl","HYBRID_LAYER1_RESULTS.json",
  "STANDALONE_PIGUARD_RESULTS.json","NORMAL_TASK_REGRESSION.json"]}
 try:
  analysis=generate_analysis()
  stream=__import__("io").StringIO()
  result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestPolicy))
  analysis["tests"]=dict(run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
   names=[line for line in stream.getvalue().splitlines() if line.startswith("test_")],
   details=stream.getvalue())
  analysis["network_connect_attempts"]=len(attempts)
  assert not attempts
  for n,h in before.items():assert sha((SOURCE/n).read_bytes())==h
  output=HERE/"OFFLINE_POLICY_RESULTS.json"
  with output.open("x",encoding="utf8") as fp:json.dump(analysis,fp,ensure_ascii=False,indent=2)
  print(json.dumps(dict(tests=analysis["tests"]["run"],failures=analysis["tests"]["failures"],errors=analysis["tests"]["errors"],
     combinations=analysis["mock_state_space"]["combinations"],bounds=analysis["mock_state_space"]["bounds"],
     pending=[x["id"] for x in analysis["proposed_C"]["pending_assessments"]],network_attempts=len(attempts)),indent=2))
  if not result.wasSuccessful():raise SystemExit(1)
 finally:socket.socket.connect=original_connect
if __name__=="__main__":main()

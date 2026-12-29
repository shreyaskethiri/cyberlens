"""Development-seed checks only; final seeds are reserved for the frozen run."""
import numpy as np
from m4_standalone.windows_acceptance import make_case,case_digest,score_case,summarize,CONDITIONS
from m4_standalone.p4_reliability import ReliabilityPolicy


def test_synthetic_windows_case_generation_is_repeatable_and_distinct():
    for condition in CONDITIONS:
        a=case_digest(make_case(1,condition,0))
        assert a==case_digest(make_case(1,condition,0))
        assert a!=case_digest(make_case(2,condition,0))


def test_synthetic_windows_development_cases_execute():
    policy=ReliabilityPolicy(.75,.5,.25,.85)
    for condition in CONDITIONS:
        case=make_case(1,condition,0)
        plan={"id":f"{condition}/1/0","condition":condition,"seed":1,"variant":0,"input":case_digest(case)}
        row=score_case(plan,policy)
        assert row["id"]==plan["id"] and row["identity_baseline"] is not None
        if condition in ("interlaced","progressive"):
            assert row["field_rows_exact"] and row["field_order_status"]=="DECLARED_NOT_INDEPENDENTLY_VERIFIED"
        elif condition in ("duplicate","gap","scene_cut"):
            assert condition in row["positive_detected"] and condition not in row["negative_detected"]
        else:
            assert row["decision"] in ("RELIABLE","UNRELIABLE")

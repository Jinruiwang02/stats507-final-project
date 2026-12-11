"""Boundary checks for leakage sensitive target construction."""
import unittest
import pandas as pd
from src.analysis import build_cohort, score, REQUIRED


class TargetTests(unittest.TestCase):
    def frame(self):
        row = dict.fromkeys(REQUIRED)
        row.update(AsOfDate='2026-09-30', Program='7A', ApprovalDate='2019-12-01',
                   FirstDisbursementDate='2020-01-01', GrossApproval=100000,
                   SBAGuaranteedApproval=75000, TermInMonths=120, LoanStatus='EXEMPT',
                   GrossChargeOffAmount=0, NaicsCode=541611)
        return pd.DataFrame([row])

    def test_event_on_calendar_anniversary(self):
        x=self.frame(); x['ChargeOffDate']='2025-01-01'
        df,_=build_cohort(x); self.assertEqual(df.target.iloc[0],1)

    def test_later_chargeoff_is_negative(self):
        x=self.frame(); x['ChargeOffDate']='2025-01-02'
        df,_=build_cohort(x); self.assertEqual(df.target.iloc[0],0)

    def test_immature_loan_excluded(self):
        x=self.frame(); x['FirstDisbursementDate']='2022-01-01'
        df,_=build_cohort(x); self.assertTrue(df.empty)

    def test_missing_known_event_date_excluded(self):
        x=self.frame(); x['LoanStatus']='CHGOFF'
        df,_=build_cohort(x); self.assertTrue(df.empty)

    def test_exempt_mature_loan_retained(self):
        df,_=build_cohort(self.frame()); self.assertEqual(df.target.iloc[0],0)

    def test_official_program_whitespace(self):
        x=self.frame(); x['Program']=' 7A'
        df,_=build_cohort(x); self.assertEqual(len(df),1)

    def test_invalid_date_excluded(self):
        x=self.frame(); x['ChargeOffDate']='2018-01-01'
        df,_=build_cohort(x); self.assertTrue(df.empty)

    def test_top10_uses_ceiling(self):
        y=[1]+[0]*10; p=[v/12 for v in range(11,0,-1)]
        result=score(y,p); self.assertEqual(result['recall_top10'],1)
        self.assertEqual(result['precision_top10'],.5)


if __name__=='__main__':
    unittest.main()

"""Unit tests for audit exclusion accounting and study period boundaries."""
import unittest
import pandas as pd
from src.analysis import build_cohort, EXCLUSION_KEYS
import test_cohort


class AuditTests(unittest.TestCase):
    def test_full_audit_closes(self):
        x=test_cohort.TargetTests().frame()
        y=x.copy(); y['LoanStatus']='CHGOFF'
        cohort,audit=build_cohort(pd.concat([x,y],ignore_index=True))
        self.assertEqual(audit['raw_rows'],len(cohort)+sum(audit[k] for k in EXCLUSION_KEYS))
        self.assertEqual(audit['known_chargeoff_missing_date'],1)


if __name__=='__main__':
    unittest.main()

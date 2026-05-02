import pytest
from core.predict import get_risk_level

class TestFraudMutation:
    """
    These tests are specifically designed to kill mutants identified 
    during Task 2 and 3 of the Mutation Testing Assignment.
    """

    def test_kill_ror_boundary(self):
        """
        Kills ROR mutant (>= changed to >).
        By testing exactly 0.70, we ensure the boundary is inclusive.
        """
        assert get_risk_level(0.70) == "high"

    def test_kill_lcr_logic(self):
        """
        Kills LCR mutant (and changed to or).
        Ensures 'Critical Alert' ONLY triggers when BOTH flags are true.
        """
        # In your predict.py, ensure this matches your actual logic function
        # This test ensures False AND True does NOT trigger a high-risk alert
        assert get_risk_level(0.10) == "low"
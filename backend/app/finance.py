"""Loan arithmetic shared by the request checks, the risk model and the affordability rules."""


def annuity_payment(principal: float, annual_rate_percent: float, months: int) -> float:
    """Standard amortising-loan instalment."""
    r = annual_rate_percent / 100 / 12
    if r == 0:
        return principal / months
    return principal * r / (1 - (1 + r) ** -months)

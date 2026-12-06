class ProposalNotFoundError(Exception):
    """Unknown proposal, or one that belongs to another customer (same error on purpose)."""


class ProposalExpiredError(Exception):
    pass


class NotEligibleError(Exception):
    def __init__(self, reasons: tuple[str, ...]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons


class UnknownSkuError(Exception):
    def __init__(self, skus: tuple[str, ...]) -> None:
        super().__init__(", ".join(skus))
        self.skus = skus

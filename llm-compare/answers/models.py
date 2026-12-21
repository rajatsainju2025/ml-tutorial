from regular import Regular, RegularConfig
from dsv41 import DSV41, DSConfig

def build(name):
    if name == "regular":                        # same TOTAL size as dsv41
        return Regular(RegularConfig())
    if name == "small":                          # same ACTIVE size as dsv41
        return Regular(RegularConfig(dim=384, hidden=832))
    if name == "dsv41":
        return DSV41(DSConfig())

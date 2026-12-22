"""Phase 2 cross-sectional panel runner.

The modules implement the locked mechanics in ``prereg/phase2.yaml`` as a library:

* ``spec``: the locked parameters, read from the pre-registration;
* ``bundle``: a verified ``trader prepare-phase2`` bundle stitched into one session panel;
* ``signals``: causal features, the cross-sectional rank label, eligibility, annual
  expanding refits with purge and embargo, and top-K selection with replacement;
* ``portfolio``: one multi-asset ledger on raw prices with costs, DTB3 cash and the
  delisting stress haircut;
* ``runner``: SPY on the same sessions, matched random portfolios and the summary.
  Library runs are exploratory (``registered: false``) and log nothing;
* ``registered``: the registered development trial (``trader phase2-dev``), which
  checks the pinned candidate hashes, appends the one Phase 2 trial to the ledger and
  logs it to MLflow.

Nothing here scores the holdout.
"""

from trader.panel.runner import run_phase2_panel
from trader.panel.spec import Phase2Spec

__all__ = ["Phase2Spec", "run_phase2_panel"]

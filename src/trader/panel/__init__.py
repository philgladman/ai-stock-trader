"""Phase 2 cross-sectional panel research runner (exploratory until the candidate is frozen).

The modules implement the locked mechanics in ``prereg/phase2.yaml`` as a library:

* ``spec``: the locked parameters, read from the pre-registration;
* ``bundle``: a verified ``trader prepare-phase2`` bundle stitched into one session panel;
* ``signals``: causal features, the cross-sectional rank label, eligibility, annual
  expanding refits with purge and embargo, and top-K selection with replacement;
* ``portfolio``: one multi-asset ledger on raw prices with costs, DTB3 cash and the
  delisting stress haircut;
* ``runner``: SPY on the same sessions, matched random portfolios and the summary.

Nothing here scores the holdout, appends a trial or logs to MLflow. Every report is
labelled exploratory (``registered: false``) until the repo owner freezes the
candidate hashes and confirms durable ledger backups.
"""

from trader.panel.runner import run_phase2_panel
from trader.panel.spec import Phase2Spec

__all__ = ["Phase2Spec", "run_phase2_panel"]

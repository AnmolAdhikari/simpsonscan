"""simpsonscan - find Simpson's paradoxes hiding in your data.

* ``scan(df, target)``          search every column pair for reversals
* ``check(df, x, y, by)``       test one specific question
* ``Finding.plot()``            draw the paradox
* ``load_berkeley()``           the classic 1973 UC Berkeley admissions data
* ``make_example()``            synthetic exercise-vs-cholesterol trend reversal
"""

from __future__ import annotations

from ._data import load_berkeley, make_example
from ._scan import Finding, ScanReport, check, scan

__all__ = ["Finding", "ScanReport", "check", "load_berkeley", "make_example", "scan"]

__version__ = "0.1.0"

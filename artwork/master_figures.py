"""Rebuild all publication figures from the R13 measurements and displayed source frames."""
import sys
from native_mechanics import first, inverse, sharp, interior, interface, samples
from native_release import decision_plane, stocks, attribution, timing, paths
from native_policy import heads, inverse_counts, budget, regimes
from native_supplement import delft, panel_stocks, controls

DRAW = dict(zip([f"Fig{i:02d}" for i in range(1,16)]+["FigS1","FigS2","FigS3"],
    [first,inverse,sharp,interior,interface,samples,decision_plane,stocks,attribution,timing,paths,heads,inverse_counts,budget,regimes,delft,panel_stocks,controls]))
if __name__=="__main__":
    for name in sys.argv[1:] or list(DRAW):
        DRAW[name]()
        print(f"Rendered {name}",flush=True)


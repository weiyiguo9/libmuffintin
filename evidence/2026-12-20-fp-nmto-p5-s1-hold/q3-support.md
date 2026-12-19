# P0 diamond OMT: Q3 design support only

Geometry at pymuffintin 0412034; P4 linear basis at 937185f; libmuffintin 03e4fc1.
No fields fitted, no right-hand side assembled, no S1 replay.

Grid 13 × 13 × 13; 1491 interstitial rows and 16960 sphere rows; 18451 total.
Counts are distinct rows before weighting, per free function. The open support of control i is (t[i], t[i+degree+1]) on the endpoint-repeated knot vector. Free j starts at 1; control i starts at 0 in the full basis. The separate roundoff column counts own-sphere points numerically placed just above a; add it to the open sphere count for the strict floating-point count.

Ranks use the joint matrix, including one shared constant column, weighted as in the fit by sqrt(max(weight,0)). SVD counts singular values strictly above 1e-12 times the largest. The rank calculation does not remove any rows.

## (a) P4 linear, native knots

7 knots per site; **11 columns, rank 11** (nullity 0).

| Site | Free j | Control i | Interstitial | Sphere (open) | Same-site boundary roundoff |
|---|---:|---:|---:|---:|---:|
| C-1 | 1 | 1 | 48 | 0 | 0 |
| C-1 | 2 | 2 | 96 | 0 | 0 |
| C-1 | 3 | 3 | 72 | 4 | 0 |
| C-1 | 4 | 4 | 108 | 8 | 0 |
| C-1 | 5 | 5 | 144 | 16 | 0 |
| C-2 | 1 | 1 | 84 | 0 | 0 |
| C-2 | 2 | 2 | 96 | 0 | 0 |
| C-2 | 3 | 3 | 84 | 4 | 0 |
| C-2 | 4 | 4 | 60 | 8 | 0 |
| C-2 | 5 | 5 | 132 | 16 | 0 |

- C-1: unsupported free j = none.
- C-2: unsupported free j = none.

## (b) P4 linear, four times the knot count

28 knots per site; **53 columns, rank 22** (nullity 31).

| Site | Free j | Control i | Interstitial | Sphere (open) | Same-site boundary roundoff |
|---|---:|---:|---:|---:|---:|
| C-1 | 1 | 1 | 0 | 0 | 0 |
| C-1 | 2 | 2 | 0 | 0 | 0 |
| C-1 | 3 | 3 | 0 | 0 | 0 |
| C-1 | 4 | 4 | 0 | 0 | 0 |
| C-1 | 5 | 5 | 0 | 0 | 0 |
| C-1 | 6 | 6 | 0 | 0 | 0 |
| C-1 | 7 | 7 | 48 | 0 | 0 |
| C-1 | 8 | 8 | 48 | 0 | 0 |
| C-1 | 9 | 9 | 0 | 0 | 0 |
| C-1 | 10 | 10 | 0 | 0 | 0 |
| C-1 | 11 | 11 | 48 | 0 | 0 |
| C-1 | 12 | 12 | 48 | 0 | 0 |
| C-1 | 13 | 13 | 0 | 0 | 0 |
| C-1 | 14 | 14 | 24 | 0 | 0 |
| C-1 | 15 | 15 | 24 | 0 | 0 |
| C-1 | 16 | 16 | 0 | 0 | 0 |
| C-1 | 17 | 17 | 0 | 4 | 0 |
| C-1 | 18 | 18 | 0 | 4 | 0 |
| C-1 | 19 | 19 | 0 | 0 | 0 |
| C-1 | 20 | 20 | 84 | 4 | 0 |
| C-1 | 21 | 21 | 84 | 4 | 0 |
| C-1 | 22 | 22 | 0 | 0 | 0 |
| C-1 | 23 | 23 | 12 | 4 | 0 |
| C-1 | 24 | 24 | 12 | 4 | 0 |
| C-1 | 25 | 25 | 0 | 0 | 0 |
| C-1 | 26 | 26 | 48 | 8 | 0 |
| C-2 | 1 | 1 | 0 | 0 | 0 |
| C-2 | 2 | 2 | 0 | 0 | 0 |
| C-2 | 3 | 3 | 24 | 0 | 0 |
| C-2 | 4 | 4 | 24 | 0 | 0 |
| C-2 | 5 | 5 | 0 | 0 | 0 |
| C-2 | 6 | 6 | 0 | 0 | 0 |
| C-2 | 7 | 7 | 60 | 0 | 0 |
| C-2 | 8 | 8 | 60 | 0 | 0 |
| C-2 | 9 | 9 | 0 | 0 | 0 |
| C-2 | 10 | 10 | 36 | 0 | 0 |
| C-2 | 11 | 11 | 36 | 0 | 0 |
| C-2 | 12 | 12 | 0 | 0 | 0 |
| C-2 | 13 | 13 | 24 | 0 | 0 |
| C-2 | 14 | 14 | 24 | 0 | 0 |
| C-2 | 15 | 15 | 0 | 0 | 0 |
| C-2 | 16 | 16 | 0 | 0 | 0 |
| C-2 | 17 | 17 | 24 | 4 | 0 |
| C-2 | 18 | 18 | 24 | 4 | 0 |
| C-2 | 19 | 19 | 0 | 0 | 0 |
| C-2 | 20 | 20 | 12 | 4 | 0 |
| C-2 | 21 | 21 | 12 | 4 | 0 |
| C-2 | 22 | 22 | 0 | 0 | 0 |
| C-2 | 23 | 23 | 60 | 4 | 0 |
| C-2 | 24 | 24 | 60 | 4 | 0 |
| C-2 | 25 | 25 | 60 | 0 | 0 |
| C-2 | 26 | 26 | 60 | 8 | 0 |

- C-1: unsupported free j = 1, 2, 3, 4, 5, 6, 9, 10, 13, 16, 19, 22, 25.
- C-2: unsupported free j = 1, 2, 5, 6, 9, 12, 15, 16, 19, 22.

## (c) P5 quintic, native knots

7 knots per site; **11 columns, rank 11** (nullity 0).

| Site | Free j | Control i | Interstitial | Sphere (open) | Same-site boundary roundoff |
|---|---:|---:|---:|---:|---:|
| C-1 | 1 | 3 | 120 | 4 | 0 |
| C-1 | 2 | 4 | 204 | 8 | 0 |
| C-1 | 3 | 5 | 264 | 20 | 0 |
| C-1 | 4 | 6 | 264 | 20 | 0 |
| C-1 | 5 | 7 | 216 | 20 | 0 |
| C-2 | 1 | 3 | 168 | 4 | 0 |
| C-2 | 2 | 4 | 180 | 8 | 0 |
| C-2 | 3 | 5 | 300 | 20 | 0 |
| C-2 | 4 | 6 | 276 | 20 | 0 |
| C-2 | 5 | 7 | 216 | 20 | 0 |

- C-1: unsupported free j = none.
- C-2: unsupported free j = none.


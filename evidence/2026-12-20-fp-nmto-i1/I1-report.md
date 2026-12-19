# G-FPNMTO-I1, class A — DIGIT / FAIL

**Only Q2 criterion 3 failed.** Raw versus masked at 40 inverse bohr differs by 118.150023582 meV (limit 1.0 meV). The raw ladder meets its 0.5 meV target: changing the cutoff from 24 to 40 changes the raw bands by at most 0.00109419175268 meV, versus 72.4333102632 meV for the masked bands. This identifies the masked reconstruction as the unconverged side on this ladder. It is not an absolute band-accuracy claim.

One formal run, 254.11 s wall. No push, rerun, adjustment, or P5 work. User decision needed on how to proceed with the failed cross-projection criterion.

## Revisions and evidence

pymuffintin fp-nmto rebased onto origin/main; all three commits remain local:

- 26bdfe34ea66b774171cdb3b8936cdc0c1414eee feat(mto)!: use the raw interstitial field and its physical mean
- 51233b245d0d8f75221b0c553eb4bbd63d2a5bc0 test(mto): freeze the diamond interstitial band comparison
- 937185fb20c4d53259eb508adfa1e6c5e5bce3e1 docs(mto): limit the masked replay to the last pre-upgrade solver (tested HEAD)

libmuffintin 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e, wheel SHA-256 f31dab320bf453e1ae8fe1ce5936e5a3f746bdf7528360812de22f2a057b9222. Venv: /Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1.

Focused tests on the rebased candidate: 24 serial passed in 1.89 s; 10 passed per MPI rank on two ranks in 5.86 s. Commands and results: /tmp/nmto-lead/P4/landing-tests.log. Gate command and preregistered header, all energies, maxima and timing: /tmp/nmto-lead/P4/gate.log.

## Q1 — PASS

Constructed masked zero coefficient in pymuffintin: C = -0.375 Ha; V_0 = -0.37500000000000006 Ha; absolute error 5.55111512313e-17 Ha (bound 1e-14 Ha). This is an arithmetic check. The native uniform-continuation identity, masked G=0 divided by the interstitial volume fraction to 1e-14 Ha, is covered separately at libmuffintin 03a62cf. The native workstream also measured zero complete-versus-blocked raw coefficient discrepancy there (bound 1e-11 Ha).

## Q2 — frozen diamond bands

One density, spherical-MT radial wells and V_0 = 0.18163497476952514 Ha; common USW cutoff 9 inverse bohr and finest field quadrature. No alignment. At 7, 24 and 40 inverse bohr, respectively: 459, 17933 and 82723 modes. Each within-projection error is relative to its own 40 inverse bohr spectrum.

| Comparison | Peak (meV) | Bound (meV) | Verdict |
|---|---:|---|---|
| Raw 7 vs 40 | 1.93215413005 | 0.5 times masked 7 vs 40 | PASS |
| Masked 7 vs 40 | 537.960216973 | comparator | — |
| Raw 24 vs 40 | 0.00109419175268 | 0.5 | PASS |
| Masked 24 vs 40 | 72.4333102632 | record only | — |
| Raw vs masked at 40 | 118.150023582 | 1.0 | FAIL |

Every maximum occurred at k index 2, fractional (0, 0.5, 0.5), band 1 (one-based).

## Complete level table (Ha)

The k indices 0, 1, 2 denote fractional coordinates (0, 0, 0), (0, 0, 0.5), (0, 0.5, 0.5). Columns v1–v4 and c1–c4 are the four valence and four conduction energies in ascending band order. All printed digits are preserved; tab-separated copy in levels.tsv.

| projection | G (bohr^-1) | k | v1 | v2 | v3 | v4 | c1 | c2 | c3 | c4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | 7 | 0 | -0.6222571592801895 | -0.2517144729324595 | -0.2450365890308337 | -0.2445837999540762 | -0.0280095845644692 | -0.0266706215046149 | -0.0211142919374962 | 0.1104100670467063 |
| raw | 7 | 1 | -0.5921116618756017 | -0.4697434642200181 | -0.3032788576200578 | -0.2942948765756823 | 0.0345201008582723 | 0.0431938613654672 | 0.0597316833021672 | 0.1400943115353332 |
| raw | 7 | 2 | -0.5184822078947713 | -0.4987832491118547 | -0.3557124850532817 | -0.3523512831808087 | 0.0588393420691065 | 0.0693944663220863 | 0.1111950411620304 | 0.1151954660303347 |
| raw | 24 | 0 | -0.6222979028290654 | -0.2517737829430893 | -0.2451002834003143 | -0.2446456089630558 | -0.0280338732686751 | -0.0266944154566376 | -0.021138703061227 | 0.1103660554037185 |
| raw | 24 | 1 | -0.5921801898520497 | -0.4697986092756003 | -0.3033344471800515 | -0.2943526833696264 | 0.0344948733329032 | 0.0431662594022734 | 0.0596929070461592 | 0.1400670742801199 |
| raw | 24 | 2 | -0.5185532534601949 | -0.4988442136106975 | -0.3557639505893653 | -0.3524052686598192 | 0.0588052799348089 | 0.0693698652200266 | 0.1111668845766282 | 0.1151688344214729 |
| raw | 40 | 0 | -0.6222978671949563 | -0.2517737529516725 | -0.2451002550022695 | -0.2446455808849996 | -0.0280338559971548 | -0.0266943982296835 | -0.0211386878666141 | 0.1103660745604557 |
| raw | 40 | 1 | -0.5921801505674991 | -0.4697985789025912 | -0.3033344171243292 | -0.2943526552163835 | 0.034494889859556 | 0.0431662732443019 | 0.0596929263050126 | 0.1400670864243264 |
| raw | 40 | 2 | -0.5185532132493896 | -0.4988441814445477 | -0.3557639211400561 | -0.3524052390368264 | 0.0588052988305189 | 0.0693698798014996 | 0.1111668973492211 | 0.1151688459693671 |
| masked | 7 | 0 | -0.6018567723976108 | -0.2326417519691688 | -0.2270661463434392 | -0.2266486916362833 | -0.0198234967696931 | -0.0184558071272954 | -0.0139404190424436 | 0.118857752478641 |
| masked | 7 | 1 | -0.5682324368915947 | -0.4511516612869402 | -0.2844086633834591 | -0.2765191471385127 | 0.0422703404778158 | 0.0495189078514803 | 0.0686438401172129 | 0.1454728241036744 |
| masked | 7 | 2 | -0.4944416066364881 | -0.4784393304396047 | -0.3374447310747984 | -0.334229154849118 | 0.067355595870952 | 0.0759347806156948 | 0.1170559877017094 | 0.1204481105546277 |
| masked | 24 | 0 | -0.6162797691341837 | -0.2463012260530406 | -0.2399591376282734 | -0.2395147623281245 | -0.0253862810828831 | -0.0240400951062115 | -0.0187870433199796 | 0.1132202966113786 |
| masked | 24 | 1 | -0.5852433097167161 | -0.4644388276566837 | -0.2979105047007467 | -0.2892518924877504 | 0.0370286457171734 | 0.0453037602685301 | 0.0626257932959862 | 0.1418890629770552 |
| masked | 24 | 2 | -0.511549404912603 | -0.4929989983552219 | -0.3505050072822777 | -0.3471658473158681 | 0.0616730330095242 | 0.0715240453611288 | 0.1131265600594732 | 0.1169533253755924 |
| masked | 40 | 0 | -0.6185701311216802 | -0.2483540604041099 | -0.2418822923244104 | -0.24143400923546 | -0.0264263812501021 | -0.0250828888890173 | -0.0197132192124782 | 0.1120847050912067 |
| masked | 40 | 1 | -0.5878630129225141 | -0.466456418101682 | -0.2999511396807643 | -0.2911642718550463 | 0.0360323139601659 | 0.0444650815317261 | 0.0614650709609702 | 0.1411672752210154 |
| masked | 40 | 2 | -0.5142112799677152 | -0.4951785114726248 | -0.3524884737949687 | -0.3491387771865294 | 0.0605475220812624 | 0.0706620002139451 | 0.1123543973926754 | 0.1162488737755082 |

## Command

Run once from /Users/zerozaki07/tmp/pymuffintin-fp-nmto:

```sh
set -eo pipefail
{
set -x
set -eo pipefail
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
export PATH="$VIRTUAL_ENV/bin:$PATH"
packet=/tmp/nmto-lead/P4
export PYTHONPATH="$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TBLIS_DIR="$(brew --prefix tblis)"
pwd
git rev-parse HEAD
git -C ../libmuffintin-03e4fc1 rev-parse HEAD
shasum -a 256 "$VIRTUAL_ENV"/wheels/*.whl "$VIRTUAL_ENV"/lib/python3.14/site-packages/libmuffintin/_native.abi3.so
/usr/bin/time -p /opt/homebrew/bin/python3 -S -u tests/check_nmto_i1.py
} 2>&1 | tee -a /tmp/nmto-lead/P4/gate.log
```

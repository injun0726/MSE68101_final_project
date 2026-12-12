# Round 2 VASP inputs — the random evaluation sample

Ten drawn with seed 0 from the 149 live candidates that have no f-block site
(Eu, Yb excluded: the INCAR carries no +U, so their f states would make the gap
meaningless). Nine need a calculation; **RbZnI3 is already labelled** and is
recalculated only as a check on the ISPIN change below.

## INCAR — identical to round 1 except ISPIN and MAGMOM

Every tag below is read off `live_jobs/round_01/*/vasprun.xml`, which is what
actually ran. Round 1 used `ISPIN = 1` and no MAGMOM; that was fine there
because every B site was d10 or s-block. This sample contains Co, Fe and Ni,
whose non-magnetic solution is not the ground state, so ISPIN = 2 is required
for the label to mean anything. RbZnI3 is the control: it is closed-shell and
already has an ISPIN = 1 label of 0.3192 eV, so its round-2 value shows
directly whether the change moves a closed-shell result.

```
SYSTEM = <formula>
ISTART = 0
ICHARG = 2
PREC   = accurate
ALGO   = Fast
NSIM   = 1
ENCUT  = 520
GGA    = PE
NELM   = 250
NELMIN = 4
EDIFF  = 1E-5
IBRION = 2
ISIF   = 3
NSW    = 300
POTIM  = 0.5
EDIFFG = -0.01
ISMEAR = 0
SIGMA  = 0.05
LREAL  = .FALSE.
LPLANE = .TRUE.
LASPH  = .TRUE.
LMAXMIX= 4
NWRITE = 2
LWAVE  = .FALSE.
LCHARG = .FALSE.
ISPIN  = 2
MAGMOM = <per candidate, below>
```

## KPOINTS — Gamma-centred, `ceil(30 / a_start)`

That rule reproduces all ten round-1 grids exactly (five got 5x5x5, five got
6x6x6). `a_start` is the POSCAR lattice constant, not the relaxed one.

```
Gamma-centred NxNxN
0
Gamma
 N N N
 0 0 0
```

## Per candidate

| composition | a_start | KPOINTS | MAGMOM (A B X X X) | POTCAR order | |
|---|---|---|---|---|---|
| AgBeF3 | 3.56 | 9x9x9 | `0.6 0.6 0.6 0.6 0.6` | `Ag Be_sv F` | calculate |
| AgCoCl3 | 5.11 | 6x6x6 | `0.6 5.0 0.6 0.6 0.6` | `Ag Co Cl` | calculate |
| AgFeBr3 | 5.48 | 6x6x6 | `0.6 5.0 0.6 0.6 0.6` | `Ag Fe_pv Br` | calculate |
| AgPtF3 | 4.26 | 8x8x8 | `0.6 0.6 0.6 0.6 0.6` | `Ag Pt F` | calculate |
| CsCoI3 | 5.89 | 6x6x6 | `0.6 5.0 0.6 0.6 0.6` | `Cs_sv Co I` | calculate |
| CsNiI3 | 5.78 | 6x6x6 | `0.6 5.0 0.6 0.6 0.6` | `Cs_sv Ni_pv I` | calculate |
| KMgI3 | 5.84 | 6x6x6 | `0.6 0.6 0.6 0.6 0.6` | `K_sv Mg_pv I` | calculate |
| NaBeBr3 | 4.82 | 7x7x7 | `0.6 0.6 0.6 0.6 0.6` | `Na_pv Be_sv Br` | calculate |
| RbZnBr3 | 5.40 | 6x6x6 | `0.6 0.6 0.6 0.6 0.6` | `Rb_sv Zn Br` | calculate |
| RbZnI3 | 5.88 | 6x6x6 | `0.6 0.6 0.6 0.6 0.6` | `Rb_sv Zn I` | **control, already labelled** |

## POTCAR

Licensed, so it is never written here. From each job folder, with `VASP_PP`
pointing at your `potpaw_PBE` directory:

```sh
# AgBeF3
cat "$VASP_PP/Ag/POTCAR" "$VASP_PP/Be_sv/POTCAR" "$VASP_PP/F/POTCAR" > POTCAR
# AgCoCl3
cat "$VASP_PP/Ag/POTCAR" "$VASP_PP/Co/POTCAR" "$VASP_PP/Cl/POTCAR" > POTCAR
# AgFeBr3
cat "$VASP_PP/Ag/POTCAR" "$VASP_PP/Fe_pv/POTCAR" "$VASP_PP/Br/POTCAR" > POTCAR
# AgPtF3
cat "$VASP_PP/Ag/POTCAR" "$VASP_PP/Pt/POTCAR" "$VASP_PP/F/POTCAR" > POTCAR
# CsCoI3
cat "$VASP_PP/Cs_sv/POTCAR" "$VASP_PP/Co/POTCAR" "$VASP_PP/I/POTCAR" > POTCAR
# CsNiI3
cat "$VASP_PP/Cs_sv/POTCAR" "$VASP_PP/Ni_pv/POTCAR" "$VASP_PP/I/POTCAR" > POTCAR
# KMgI3
cat "$VASP_PP/K_sv/POTCAR" "$VASP_PP/Mg_pv/POTCAR" "$VASP_PP/I/POTCAR" > POTCAR
# NaBeBr3
cat "$VASP_PP/Na_pv/POTCAR" "$VASP_PP/Be_sv/POTCAR" "$VASP_PP/Br/POTCAR" > POTCAR
# RbZnBr3
cat "$VASP_PP/Rb_sv/POTCAR" "$VASP_PP/Zn/POTCAR" "$VASP_PP/Br/POTCAR" > POTCAR
# RbZnI3
cat "$VASP_PP/Rb_sv/POTCAR" "$VASP_PP/Zn/POTCAR" "$VASP_PP/I/POTCAR" > POTCAR
```

The order is A, B, X, matching the POSCAR species line.

## PBS — template, nothing here knows your cluster

```bash
#!/bin/bash
#PBS -N <formula>
#PBS -q QUEUE_NAME            # <- fill in
#PBS -l nodes=1:ppn=NCPU      # <- fill in
#PBS -l walltime=HH:MM:SS     # <- fill in
#PBS -j oe

cd "$PBS_O_WORKDIR"
# module load YOUR_VASP_MODULE   # <- fill in
VASP=/path/to/vasp_std           # <- fill in
NP=NCPU                          # <- fill in

# Relax twice, the second run from the first run's CONTCAR. The gap is read
# from the final electronic structure of the second relaxation, not from a
# separate static run. Same protocol as round 1.
mpirun -np $NP $VASP > run1.log
cp CONTCAR POSCAR
mpirun -np $NP $VASP > run2.log
```

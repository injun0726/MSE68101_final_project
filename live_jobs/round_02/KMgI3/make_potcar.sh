#!/bin/sh
# POTCAR is licensed. Point VASP_PP at your own potpaw_PBE directory.
: "${VASP_PP:?set VASP_PP to the directory holding the element folders}"
cat "$VASP_PP/K_sv/POTCAR" "$VASP_PP/Mg_pv/POTCAR" "$VASP_PP/I/POTCAR" > POTCAR

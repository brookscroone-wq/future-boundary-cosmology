#!/bin/sh
set -eu
src=$(realpath "$1")
here=$(dirname "$(realpath "$0")")
make -C "$src" -j2 libclass.a
cd "$src"
c++ -O2 -std=c++11 -pthread -DHYREC -Iinclude -Iexternal/RecfastCLASS -Iexternal/heating -Iexternal/HyRec2020 -Iexternal/Halofit -Iexternal/HMcode "$here/export_class.cpp" -o "$here/export_class" libclass.a -lm

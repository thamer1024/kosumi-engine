# Builds small C++ programs that call KataGo 1.19.0 functions directly and print JSON.
# Sources under reference/ are only read; all output goes to
# build/cpp-probe-VERSION/, so that objects of two KataGo versions never mix.
#
#   make -C tools/cpp-probe            # build every probe
#   build/cpp-probe-1.19.0/board_probe 9 B:E5 W:C3   # run one
#
# Only the KataGo sources that compile without Eigen and a neural-net backend are used.

ROOT := $(abspath ../..)
KATAGO := $(ROOT)/reference/katago-src/cpp
# The version checked out in reference/katago-src.
KATAGO_VERSION := 1.19.0
OUT := $(ROOT)/build/cpp-probe-$(KATAGO_VERSION)
CXX ?= g++
CXXFLAGS := -std=c++17 -O2 -g -pthread -I$(KATAGO) -I$(KATAGO)/external/filesystem-1.5.8/include -DNO_GIT_REVISION -DBYTE_ORDER=1234 -DLITTLE_ENDIAN=1234 -DBIG_ENDIAN=4321 -w
LDLIBS := -pthread -lz

KATAGO_SOURCES := \
	core/global.cpp core/hash.cpp core/rand.cpp core/md5.cpp core/sha2.cpp core/timer.cpp \
	core/test.cpp core/bsearch.cpp core/fancymath.cpp core/datetime.cpp \
	game/board.cpp game/rules.cpp game/boardhistory.cpp game/graphhash.cpp \
	neuralnet/nninputs.cpp neuralnet/desc.cpp neuralnet/modelversion.cpp neuralnet/sgfmetadata.cpp \
	core/fileutils.cpp
KATAGO_OBJECTS := $(patsubst %.cpp,$(OUT)/katago/%.o,$(KATAGO_SOURCES))

PROBES := board_probe board_random rules_probe history_random nninputs_random model_desc_probe rand_probe
PROBE_BINS := $(addprefix $(OUT)/,$(PROBES))

all: $(PROBE_BINS)

$(OUT)/katago/%.o: $(KATAGO)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OUT)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OUT)/%: $(OUT)/%.o $(KATAGO_OBJECTS)
	$(CXX) $^ $(LDLIBS) -o $@

.PHONY: all
.SECONDARY:

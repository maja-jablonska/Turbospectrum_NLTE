# Build the MARCS model-atmosphere interpolators (needed for model_atmosphere.selection = "interpolate").
#   make -C interpolator          # gfortran (default)
#   make -C interpolator FC=ifort
ifeq ($(origin FC),default)
FC = gfortran
endif
FFLAGS ?= -O2 -std=legacy
ifeq ($(FC),gfortran)
NLTE_SUFFIX = _gfort
endif

BINS = interpol_modeles interpol_multi interpol_modeles_nlte interpol_multi_nlte

all: $(BINS)

interpol_modeles: interpol_modeles.f
	$(FC) $(FFLAGS) -o $@ $<
interpol_multi: interpol_multi.f
	$(FC) $(FFLAGS) -o $@ $<
interpol_modeles_nlte: interpol_modeles_nlte$(NLTE_SUFFIX).f
	$(FC) $(FFLAGS) -o $@ $<
interpol_multi_nlte: interpol_multi_nlte$(NLTE_SUFFIX).f
	$(FC) $(FFLAGS) -o $@ $<

clean:
	rm -f $(BINS)

.PHONY: all clean

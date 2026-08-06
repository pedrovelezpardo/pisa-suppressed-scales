#!/usr/bin/env Rscript
# Validación externa del bifactor contra mirt.
# Uso: Rscript validar_mirt.R mirt_PRT.csv
suppressMessages(library(mirt))
args <- commandArgs(trailingOnly = TRUE)
arch <- if (length(args)) args[1] else "mirt_PRT.csv"

dat <- read.csv(arch)
J <- ncol(dat)
INV <- c(1, 3, 4, 7, 10)          # ítems de valencia invertida en ST345

mod <- mirt.model(sprintf("G = 1-%d\nM = %s", J, paste(INV, collapse = ",")))
t0 <- Sys.time()
fit <- mirt(dat, mod, itemtype = "gpcm", method = "EM", quadpts = 21,
            technical = list(NCYCLES = 3000), verbose = FALSE)
cat(sprintf("%s   n = %d   %.0f s   convergió: %s\n", arch, nrow(dat),
            as.numeric(difftime(Sys.time(), t0, units = "secs")),
            extract.mirt(fit, "converged")))

co <- coef(fit, simplify = TRUE)$items
a1 <- co[, "a1"]; a2 <- co[, "a2"]
# mirt puede devolver el factor con el signo invertido: es indeterminación rotacional,
# no una discrepancia. Se comparan magnitudes.
a1 <- abs(a1); a2 <- abs(a2)
om <- sum(a2[INV]^2) / (sum(a1[INV]^2) + sum(a2[INV]^2))
cat(sprintf("omega_metodo (mirt) = %.4f\n", om))
cat("a_g (mirt):", sprintf("%.4f", a1), "\n")
cat("a_m (mirt):", sprintf("%.4f", a2), "\n")
write.csv(data.frame(item = rownames(co), a_g = a1, a_m = a2),
          sub("\\.csv$", "_mirt.csv", arch), row.names = FALSE)

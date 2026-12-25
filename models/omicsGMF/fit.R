args <- commandArgs(TRUE)
if (length(args) >= 5) .libPaths(c(args[5], .libPaths()))
suppressPackageStartupMessages(library(omicsGMF))
setwd(args[1])
set.seed(as.integer(args[2]))
rank <- as.integer(args[3])
read_table <- function(path) {
  read.csv(path, row.names=1, check.names=FALSE, na.strings="", colClasses="character")
}
meta <- read_table("metadata.csv")
y <- as.matrix(read_table("matrix.csv"))
storage.mode(y) <- "double"
stopifnot(identical(rownames(y), rownames(meta)))
# 保留实验分组，只减去中心化的板效应。
meta$plate <- factor(meta$plate)
group_field <- if ("biological_group" %in% names(meta)) "biological_group" else "role"
terms_used <- group_field
if (nlevels(meta$plate) > 1) terms_used <- c(terms_used, "plate")
X <- model.matrix(reformulate(terms_used), meta)
write.csv(X, "design.csv")
stopifnot(qr(X)$rank == ncol(X))
keep <- apply(is.finite(y), 2, function(ok) {
  sum(ok) >= ncol(X) + 3 && qr(X[ok, , drop=FALSE])$rank == ncol(X)
})
write.csv(data.frame(protein=colnames(y), keep), "support.csv", row.names=FALSE)
if (sum(keep) <= rank) stop("可拟合蛋白不足，请检查分组和板号")
a <- t(y[,keep,drop=FALSE])
fit <- calculateGMF(a, X=X, family=gaussian(), ncomponents=rank, ntop=NULL,
                    scale=FALSE, method="sgd", sampling="block",
                    control.alg=list(maxiter=2000L, verbose=FALSE),
                    control.init=list(niter=5), crossval=FALSE)
beta <- attr(fit, "Beta")
if (is.null(beta)) beta <- attr(fit, "B")
if (nrow(beta) != ncol(X)) beta <- t(beta)
stopifnot(all(is.finite(beta)), nrow(beta)==ncol(X), ncol(beta)==sum(keep))
ix <- which(attr(X, "assign")==2)
offset <- matrix(0, nrow(y), sum(keep))
if (length(ix)) offset <- scale(X[,ix,drop=FALSE], scale=FALSE) %*% beta[ix,,drop=FALSE]
if (args[4]=="only") offset[] <- 0
y[,keep] <- y[,keep] - offset
write.csv(y, "adjusted.csv")
if (args[4]!="no") {
  se <- SummarizedExperiment(assays=list(intensity=a))
  b <- assay(imputeGMF(se, sgdGMF_reducedDims=fit), "imputedAssay")
  stopifnot(identical(dim(b), dim(a)), all(is.finite(b[is.na(a)])))
  a[is.na(a)] <- b[is.na(a)]
  y[,keep] <- t(a) - offset
  write.csv(y, "predicted.csv")
  # 仅用于在遮蔽验证时还原原始 log2 尺度，未拟合蛋白没有扣除板效应。
  technical <- matrix(0, nrow(y), ncol(y), dimnames=dimnames(y))
  technical[,keep] <- offset
  write.csv(technical, "technical_offsets.csv")
}
capture.output(sessionInfo(), file="session.txt")





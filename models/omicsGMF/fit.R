args <- commandArgs(TRUE)
if (length(args) >= 5) .libPaths(c(args[5], .libPaths()))
suppressPackageStartupMessages(library(omicsGMF))
setwd(args[1])
set.seed(as.integer(args[2]))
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
terms_used <- character()
if (length(unique(meta[[group_field]])) > 1) terms_used <- group_field
if (nlevels(meta$plate) > 1) terms_used <- c(terms_used, "plate")
X <- model.matrix(if (length(terms_used)) reformulate(terms_used) else ~1, meta)
write.csv(X, "design.csv")
stopifnot(qr(X)$rank == ncol(X))
keep <- apply(is.finite(y), 2, function(ok) {
  sum(ok) >= ncol(X) + 3 && qr(X[ok, , drop=FALSE])$rank == ncol(X)
})
write.csv(data.frame(protein=colnames(y), keep), "support.csv", row.names=FALSE)
a <- t(y[,keep,drop=FALSE])
settings <- list(x=a, X=X, family=gaussian(), ntop=NULL, scale=FALSE,
                 method="sgd", sampling="block", control.alg=list(maxiter=2000L, verbose=FALSE),
                 control.init=list(niter=5))
if (file.exists("feature_covariates.csv")) {
  features <- as.matrix(read_table("feature_covariates.csv"))
  stopifnot(identical(rownames(features), colnames(y)))
  storage.mode(features) <- "double"
  stopifnot(all(is.finite(features)))
  # 保留原有的进样截距，在通过支持度筛选的蛋白上标准化并去除共线列。
  z <- features[keep,,drop=FALSE]
  z <- z[,apply(z, 2, sd) > 0, drop=FALSE]
  if (!ncol(z)) stop("omicsGMF 筛选后的肽段协变量全部为常量")
  z <- scale(z)
  decomp <- qr(z)
  settings$Z <- cbind("(Intercept)"=1, z[,decomp$pivot[seq_len(decomp$rank)],drop=FALSE])
  write.csv(settings$Z, "feature_design.csv")
}
if (args[3] == "auto") {
  candidates <- c(1L, 2L, 4L, 8L)
  candidates <- candidates[candidates < min(nrow(a), ncol(a) - ncol(X))]
  if (!length(candidates)) stop("omicsGMF 没有可用的候选秩，请检查设计自由度")
  # 每次拆分独立初始化，避免将内部验证位置用于低秩初值。
  cv <- do.call(calculateCVGMF, c(settings, list(ncomponents=candidates,
      control.cv=list(criterion="mse", nfolds=2L, proportion=0.12, init="separate"))))
  stopifnot(all(is.finite(cv$mse)), setequal(cv$ncomp, candidates),
            all(table(cv$ncomp) == 2L))
  scores <- aggregate(mse ~ ncomp, cv, mean)
  rank <- scores$ncomp[which.min(scores$mse)]
  cv$selected <- cv$ncomp == rank
  write.csv(cv, "rank_selection.csv", row.names=FALSE)
  set.seed(as.integer(args[2]))
} else {
  rank <- as.integer(args[3])
}
if (rank <= 0 || min(dim(a)) <= rank) stop("无效的 omicsGMF 秩，请检查分组和板号")
fit <- do.call(calculateGMF, c(settings, list(ncomponents=rank, crossval=FALSE)))
if (!is.null(settings$Z)) {
  stopifnot(isTRUE(all.equal(unname(attr(fit, "Z")), unname(settings$Z), check.attributes=FALSE)))
}
beta <- attr(fit, "Beta")
if (is.null(beta)) beta <- attr(fit, "B")
if (nrow(beta) != ncol(X)) beta <- t(beta)
stopifnot(all(is.finite(beta)), nrow(beta)==ncol(X), ncol(beta)==sum(keep))
ix <- which(attr(X, "assign") == match("plate", terms_used))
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





# 仅从冻结输入做对照审核，原实验目录只读。结果写至独立目录。
args <- commandArgs(TRUE)
.libPaths(c(normalizePath(args[1], mustWork=TRUE), .libPaths()))
suppressPackageStartupMessages(library(omicsGMF))
stopifnot(as.character(packageVersion("omicsGMF"))=="1.0.0",
          as.character(packageVersion("sgdGMF"))=="1.0.1")
dest <- args[2]
dir.create(dest, recursive=TRUE, showWarnings=FALSE)
read_matrix <- function(path) {
    as.matrix(read.csv(path, row.names=1, check.names=FALSE, na.strings=""))
}
# 预先列出所有对照。改变设计矩阵时仍固定原版支持蛋白集合。
spec <- data.frame(arm=c("baseline","rank1","rank3","long","plate_only"),
                   rank=c(2L,1L,3L,2L,2L))
runs <- Sys.glob("output/validation/*/20261226_143920_213338")
stopifnot(length(runs)==3)
for (run in runs) {
    dataset <- basename(dirname(run))
    folder <- file.path(run,"omicsGMF","omicsGMF")
    y <- read_matrix(file.path(folder,"matrix.csv"))
    X <- read_matrix(file.path(folder,"design.csv"))
    meta <- read.csv(file.path(folder,"metadata.csv"), row.names=1)
    support <- read.csv(file.path(folder,"support.csv"))
    stopifnot(identical(rownames(X),rownames(y)), identical(rownames(meta),rownames(y)),
              identical(support$protein,colnames(y)))
    a <- t(y[,support$keep])
    qc <- meta$role=="calibration"
    complete <- colSums(is.na(y[qc,]))==0
    for (i in seq_len(nrow(spec))) {
        arm <- spec$arm[i]

        design <- if (arm=="plate_only") X[,c(TRUE,grepl("^plate",colnames(X)[-1]))] else X
        ctrl <- if (arm=="long") list(maxiter=10000L,tol=.001,verbose=FALSE) else list(maxiter=2000L,verbose=FALSE)
        set.seed(12007)
        fit <- calculateGMF(a,X=design,family=gaussian(),ncomponents=spec$rank[i],
                            ntop=NULL,scale=FALSE,method="sgd",sampling="block",
                            control.alg=ctrl,control.init=list(niter=5),crossval=FALSE)
        beta <- attr(fit,"Beta")
        stopifnot(identical(rownames(beta),rownames(a)),ncol(beta)==ncol(design),all(is.finite(beta)))
        plate <- grepl("^plate",colnames(design))
        correction <- scale(design[,plate,drop=FALSE],scale=FALSE) %*% t(beta[,plate,drop=FALSE])
        if (arm=="baseline") {
            saved <- read_matrix(file.path(folder,"technical_offsets.csv"))[,support$keep]
            err <- max(abs(correction-saved))
            stopifnot(err<1e-7)
        }
        z <- y
        z[,support$keep] <- y[,support$keep]-correction
        v <- 2^z[qc,complete]
        cv <- median(100*apply(v,2,sd)/colMeans(v))
        result <- data.frame(dataset=dataset,arm=arm,rank=spec$rank[i],maxiter=ctrl$maxiter,
                             qc_proteins=sum(complete),median_qc_cv_pct=cv,
                             replay_error=if (arm=="baseline") err else NA)
        print(result)
        write.csv(result,file.path(dest,paste0(dataset,"_",arm,".csv")),row.names=FALSE)
    }
}


# 输入为研究进样 × 蛋白的按行双精度序列，与 R 的蛋白 × 进样列优先顺序一致。
args <- commandArgs(TRUE)
source(args[1])
p <- as.integer(args[2])
n <- as.integer(args[3])
set.seed(as.integer(args[4]))
mistot <- as.numeric(args[5])
repeats <- as.integer(args[6])
weights <- as.numeric(args[7:length(args)])
y <- matrix(readBin("study.bin", "double", n = n * p, endian = "little"), nrow = p)
stopifnot(ncol(y) == n)
# omicsGMF paper三档混合模拟的随机数顺序，纯机制放在混合模拟之后。
for (pure in c(FALSE, TRUE)) {
  for (i in seq_len(repeats)) {
    for (j in which((weights %in% c(0, 1)) == pure)) {
      sim <- imputation_NAs(y, MISTOT = mistot, MNAR = weights[j])
      # 原脚本的 MAR 部分在剩余观测上按常数概率抽取。
      codes <- sim$MAR + 2L * sim$MNAR
      stopifnot(all(codes <= 2L), identical(is.na(sim$data), is.na(y) | codes > 0L))
      file <- gzfile(sprintf("mask_%02d_%03d.bin.gz", j, i), "wb")
      writeBin(as.raw(codes), file)
      close(file)
    }
  }
}

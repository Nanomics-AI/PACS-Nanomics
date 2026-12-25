# 蛋白组模拟数据生成器（单一设计 / 重复设计）
# HELP = Heavy Labeled Peptides（重标肽段），同时存在于 Sample 与 QC 中
simulate_protein <- function(
    N = 500, # Sample 总观测行数（含重复测样）
    G = 200, # 蛋白
    K = 3, # 潜变量
    
    repeated = TRUE,          # 是否重复测样
    n_rep = 5,                # 每个 sample_name 的重复次数
    rep_sd = 0,               # 重复测样间额外独立技术扰动 SD（按行独立）
    cross_plate_rep = FALSE,  # 重复测样是否尽量分散到不同 plate
    
    # QC 参数
    n_qc_per_plate = 5,
    qc_missing_rate = 0.05,
    qc_drift_sd = 0.0,        # QC 额外进样/批次漂移 SD（可选）
    
    # Heavy Labeled Peptides (HELP) 参数：同时存在于 Sample 和 QC 中
    help_coverage = 1.0,      # HELP 覆盖的蛋白比例 (0, 1]
    help_offset = 0,          # HELP 相对内源基线 alpha 的 log 偏移
    help_tech_scale = 1,      # HELP 受 plate 偏移的缩放比例
    help_sd = NULL,           # 默认 sigma * 0.5
    help_missing_rate = 0.0,  # HELP 自身缺失率（在覆盖蛋白内）
    
    n_plate = 5,
    tech_sd = 1.5,
    bio_min = .5,
    bio_max = 2,
    
    latent_sd = .7,
    de_rate = .2,
    sigma = .3,
    
    missing_rate = .3,
    mechanism = c('MNAR', 'MCAR'),
    mechanism_ratio = NULL,
    mnar_beta = 2,
    confounding = .5,
    seed = 123
) {
  set.seed(seed)
  mechanism <- match.arg(mechanism, c('MNAR', 'MCAR'), several.ok = TRUE)
  if (is.null(mechanism_ratio)) {
    mechanism_ratio <- if (length(mechanism) == 1) {
      1
    } else {
      c(MNAR = .7, MCAR = .3)[mechanism]
    }
  }
  if (is.null(help_sd)) help_sd <- sigma * 0.5
  
  stopifnot(
    !anyDuplicated(mechanism),
    length(mechanism_ratio) == length(mechanism),
    all(is.finite(mechanism_ratio)),
    all(mechanism_ratio >= 0),
    sum(mechanism_ratio) > 0,
    missing_rate >= 0, missing_rate < 1,
    qc_missing_rate >= 0, qc_missing_rate < 1,
    help_missing_rate >= 0, help_missing_rate < 1,
    help_coverage > 0, help_coverage <= 1,
    confounding >= 0, confounding <= 1,
    n_plate >= 2,
    N > n_plate + K + 1,
    G >= K, K >= 1,
    de_rate >= 0, de_rate <= 1,
    is.numeric(n_rep), length(n_rep) == 1, n_rep >= 1,
    rep_sd >= 0, qc_drift_sd >= 0,
    n_qc_per_plate >= 0, help_sd >= 0
  )
  
  # 1. Sample 结构与重复测样映射
  use_rep <- isTRUE(repeated) && n_rep > 1
  n_bio <- if (use_rep) max(1L, ceiling(N / n_rep)) else N
  bio_names <- sprintf(paste0('Bio_%0', nchar(n_bio), 'd'), seq_len(n_bio))
  bio_idx <- if (use_rep) {
    rep(seq_len(n_bio), each = n_rep, length.out = N)
  } else {
    seq_len(N)
  }
  sample_name <- factor(bio_names[bio_idx], levels = bio_names)
  rep_id <- if (use_rep) ave(seq_len(N), sample_name, FUN = seq_along) else rep(1L, N)
  
  bio_anchor_plate <- ((seq_len(n_bio) - 1L) %% n_plate) + 1L
  disease_bio <- ifelse(
    rbinom(
      n_bio,
      1,
      plogis(confounding * seq(-3, 3, length.out = n_plate)[bio_anchor_plate])
    ) == 1,
    'Disease',
    'Control'
  )
  disease <- factor(disease_bio[bio_idx], levels = c('Control', 'Disease'))
  
  # plate 分配：疾病状态按 bio_anchor_plate 生成，因此 plate 必须由 anchor 决定，
  # 否则 confounding 不会生效。
  #   cross_plate_rep = FALSE：同一 bio 的所有重复都落在 anchor plate 上
  #   cross_plate_rep = TRUE ：重复按 rep_id 轮转分散到不同 plate
  if (use_rep && isTRUE(cross_plate_rep)) {
    if (n_rep >= n_plate) {
      warning(
        'cross_plate_rep = TRUE 且 n_rep >= n_plate：每个 bio 的重复会覆盖所有 plate，',
        '疾病与 plate 的混杂被抵消（confounding 不生效）。',
        call. = FALSE
      )
    }
    plate_int <- ((bio_anchor_plate[bio_idx] + rep_id - 2L) %% n_plate) + 1L
  } else {
    plate_int <- bio_anchor_plate[bio_idx]
  }
  plate <- factor(plate_int, levels = seq_len(n_plate))
  
  meta_sample <- data.frame(
    sample_id = paste0('S', seq_len(N)),
    sample_name = as.character(sample_name),
    rep_id = rep_id,
    plate = plate,
    disease = disease,
    sample_type = 'Sample',
    stringsAsFactors = FALSE
  )
  
  # 2. 设计矩阵与效应生成
  X_tech_s <- model.matrix(~plate, meta_sample)[, -1, drop = FALSE]
  X_bio <- model.matrix(~disease, meta_sample)[, -1, drop = FALSE]
  X <- cbind(X_tech_s, X_bio)
  D <- cbind(Intercept = 1, X)
  q <- qr(D)
  stopifnot(q$rank == ncol(D))
  
  alpha <- rnorm(G, 15, 1)
  M_baseline <- matrix(alpha, N, G, byrow = TRUE)
  
  B_tech <- matrix(
    rnorm(G * ncol(X_tech_s), sd = tech_sd),
    G,
    dimnames = list(NULL, colnames(X_tech_s))
  )
  M_tech <- tcrossprod(X_tech_s, B_tech)
  
  B_bio <- matrix(0, G, ncol(X_bio), dimnames = list(NULL, colnames(X_bio)))
  DE_idx <- sample.int(G, round(G * de_rate))
  B_bio[DE_idx, 1] <- sample(c(-1, 1), length(DE_idx), replace = TRUE) *
    runif(length(DE_idx), bio_min, bio_max)
  M_bio <- tcrossprod(X_bio, B_bio)
  
  U_bio <- matrix(rnorm(n_bio * K), n_bio, K)
  U <- scale(qr.resid(q, U_bio[bio_idx, , drop = FALSE]))
  V <- matrix(rnorm(G * K, sd = latent_sd), G, K)
  M_latent <- tcrossprod(U, V)
  
  M_rep <- if (use_rep && rep_sd > 0) {
    matrix(rnorm(N * G, sd = rep_sd), N, G)
  } else {
    matrix(0, N, G)
  }
  
  E_sample <- matrix(rnorm(N * G, sd = sigma), N, G)
  mu <- M_baseline + M_tech + M_bio + M_latent + M_rep
  Y_sample <- mu + E_sample
  colnames(Y_sample) <- paste0('Protein_', seq_len(G))
  rownames(Y_sample) <- meta_sample$sample_id
  
  # 3. Sample 缺失生成（MNAR + MCAR）
  make_missing <- function(Y_mat, miss_rate, mech, mech_ratio, beta) {
    missing_type <- matrix('Observed', nrow(Y_mat), ncol(Y_mat))
    Y_obs <- Y_mat
    total <- round(length(Y_mat) * miss_rate)
    if (total <= 0) return(list(Y_obs = Y_obs, missing_type = missing_type))
    raw <- total * mech_ratio / sum(mech_ratio)
    counts <- floor(raw)
    rem <- total - sum(counts)
    if (rem > 0) {
      ord <- order(raw - counts, decreasing = TRUE)[seq_len(rem)]
      counts[ord] <- counts[ord] + 1
    }
    available <- seq_along(Y_mat)
    z <- as.numeric(scale(as.vector(Y_mat)))
    w <- pmax(plogis(-beta * z), .Machine$double.xmin)
    for (i in seq_along(mech)) {
      if (counts[i] > 0) {
        idx <- available[sample.int(
          length(available),
          counts[i],
          prob = if (mech[i] == 'MNAR') w[available] else NULL
        )]
        missing_type[idx] <- mech[i]
        available <- setdiff(available, idx)
      }
    }
    Y_obs[missing_type != 'Observed'] <- NA_real_
    list(Y_obs = Y_obs, missing_type = missing_type)
  }
  
  s_miss <- make_missing(Y_sample, missing_rate, mechanism, mechanism_ratio, mnar_beta)
  Y_sample_train <- s_miss$Y_obs
  missing_type_sample <- s_miss$missing_type
  
  # 4. HELP 通道辅助函数（共享 alpha + help_offset 与 help_tech_scale * B_tech）
  n_help_prot <- max(1L, round(G * help_coverage))
  help_prot_idx <- sort(sample.int(G, n_help_prot))
  non_help_idx <- setdiff(seq_len(G), help_prot_idx)
  
  make_help_for <- function(plate_vec, row_ids, miss_rate) {
    n_rows <- length(plate_vec)
    if (n_rows == 0) return(NULL)
    X_t <- model.matrix(~plate, data = data.frame(plate = plate_vec))[, -1, drop = FALSE]
    mu_h <- matrix(alpha + help_offset, n_rows, G, byrow = TRUE) +
      help_tech_scale * tcrossprod(X_t, B_tech)
    H_true <- mu_h + matrix(rnorm(n_rows * G, sd = help_sd), n_rows, G)
    if (length(non_help_idx) > 0) H_true[, non_help_idx] <- NA_real_
    colnames(H_true) <- paste0('Protein_', seq_len(G))
    rownames(H_true) <- row_ids
    
    H_obs <- H_true
    if (miss_rate > 0 && length(help_prot_idx) > 0) {
      sub_vals <- H_obs[, help_prot_idx, drop = FALSE]
      avail <- which(!is.na(sub_vals))
      n_m <- min(length(avail), round(length(avail) * miss_rate))
      if (n_m > 0) {
        m_idx <- sample(avail, n_m)
        sub_vals[m_idx] <- NA_real_
        H_obs[, help_prot_idx] <- sub_vals
      }
    }
    list(H_true = H_true, H_obs = H_obs)
  }
  
  help_sample <- make_help_for(plate, meta_sample$sample_id, help_missing_rate)
  
  # 5. QC 样本（含自身伴随的 HELP）
  if (n_qc_per_plate > 0) {
    meta_qc <- expand.grid(
      plate = factor(levels(plate), levels = levels(plate)),
      rep_id = seq_len(n_qc_per_plate),
      KEEP.OUT.ATTRS = FALSE
    )
    meta_qc$sample_id <- paste0('QC_', seq_len(nrow(meta_qc)))
    meta_qc$sample_name <- 'Pooled_QC'
    meta_qc$disease <- factor(NA, levels = c('Control', 'Disease'))
    meta_qc$sample_type <- 'QC'
    meta_qc <- meta_qc[, colnames(meta_sample)]
    
    X_tech_q <- model.matrix(~plate, meta_qc)[, -1, drop = FALSE]
    drift_q <- if (qc_drift_sd > 0) {
      matrix(rnorm(nrow(meta_qc) * G, sd = qc_drift_sd), nrow(meta_qc), G)
    } else {
      0
    }
    Y_qc <- matrix(alpha, nrow(meta_qc), G, byrow = TRUE) +
      tcrossprod(X_tech_q, B_tech) +
      drift_q +
      matrix(rnorm(nrow(meta_qc) * G, sd = sigma), nrow(meta_qc), G)
    colnames(Y_qc) <- paste0('Protein_', seq_len(G))
    rownames(Y_qc) <- meta_qc$sample_id
    
    q_miss <- make_missing(Y_qc, qc_missing_rate, 'MCAR', 1, mnar_beta)
    Y_qc_train <- q_miss$Y_obs
    missing_type_qc <- q_miss$missing_type
    help_qc <- make_help_for(meta_qc$plate, meta_qc$sample_id, help_missing_rate)
  } else {
    meta_qc <- meta_sample[0, , drop = FALSE]
    Y_qc <- matrix(numeric(0), 0, G)
    Y_qc_train <- Y_qc
    missing_type_qc <- matrix(character(0), 0, G)
    help_qc <- list(H_true = Y_qc, H_obs = Y_qc)
  }
  
  # 6. 合并 Sample + QC（不再把 HELP 当独立行拼入）
  metadata <- rbind(meta_sample, meta_qc)
  Y <- rbind(Y_sample, Y_qc)
  Y_train <- rbind(Y_sample_train, Y_qc_train)
  missing_type <- rbind(missing_type_sample, missing_type_qc)
  H_true <- rbind(help_sample$H_true, help_qc$H_true)
  H_obs <- rbind(help_sample$H_obs, help_qc$H_obs)
  
  # 7. Log 空间 HELP 归一化参考
  #    每个蛋白先用自己的 HELP 列均值中心化；该蛋白没有 HELP（未覆盖或 HELP 自身缺失）时，
  #    回退到该行在已覆盖蛋白上的 HELP 行均值。Y_train 自身缺失的格子保持 NA，不做填补。
  help_center <- colMeans(H_obs, na.rm = TRUE)
  H_centered <- sweep(H_obs, 2, help_center, '-')
  
  row_ref <- rowMeans(H_centered, na.rm = TRUE)
  row_ref[is.nan(row_ref)] <- 0
  na_idx <- which(is.na(H_centered), arr.ind = TRUE)
  if (nrow(na_idx) > 0) H_centered[na_idx] <- row_ref[na_idx[, 1]]
  
  Y_help_norm <- Y_train - H_centered
  
  list(
    Y = Y,
    Y_train = Y_train,
    Y_sample = Y_sample,
    Y_sample_train = Y_sample_train,
    Y_qc = Y_qc,
    Y_qc_train = Y_qc_train,
    H_true = H_true,
    H_obs = H_obs,
    H_sample = help_sample$H_obs,
    H_qc = help_qc$H_obs,
    Y_help_norm = Y_help_norm,
    H_centered = H_centered,
    help_prot_idx = help_prot_idx,
    metadata = metadata,
    n_bio = n_bio,
    X = X,
    D = D,
    X_tech = X_tech_s,
    X_bio = X_bio,
    alpha = alpha,
    B_tech = B_tech,
    B_bio = B_bio,
    U = U,
    V = V,
    M_baseline = M_baseline,
    M_tech = M_tech,
    M_bio = M_bio,
    M_latent = M_latent,
    M_rep = M_rep,
    mu = mu,
    mu_corrected = mu - M_tech,
    Y_corrected = Y_sample - M_tech,
    DE_idx = DE_idx,
    missing = is.na(Y_train),
    missing_type = missing_type,
    mechanism = mechanism,
    confounding = confounding
  )
}

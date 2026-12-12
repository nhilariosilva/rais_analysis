library(survival)
library(LTRCforests)

fit_predict_ltrcrrf <- function(L_train, y_train, delta_train, X_train,
                                X_test, ts_grid,
                                ntree = 100L, mtry = 10L, nodesize = NULL,
                                nsplit = 10L, batch_size = 2000L,
                                n_cores = max(1L, parallel::detectCores() - 1L),
                                seed = 42L) {
  set.seed(seed)
  options(rf.cores = n_cores, mc.cores = n_cores)
  
  ts_grid <- as.numeric(ts_grid)
  X_train <- as.matrix(X_train)
  X_test  <- as.matrix(X_test)
  p <- ncol(X_train)
  feat_names <- paste0("x", seq_len(p))
  
  df_train <- as.data.frame(X_train)
  colnames(df_train) <- feat_names
  df_train$L     <- as.numeric(L_train)
  df_train$y     <- as.numeric(y_train)
  df_train$delta <- as.numeric(delta_train)
  
  valid <- df_train$y > df_train$L
  if (!all(valid)) {
    warning(sprintf("Dropped %d training rows with y <= L.", sum(!valid)))
    df_train <- df_train[valid, , drop = FALSE]
  }
  
  if (is.null(nodesize)) {
    nodesize <- max(as.integer(ceiling(sqrt(nrow(df_train)))), 15L)
  }
  
  form <- as.formula(paste("Surv(L, y, delta) ~", paste(feat_names, collapse = " + ")))
  
  cat(sprintf("Fitting ltrcrrf on n=%d, p=%d (ntree=%d, mtry=%d, nodesize=%d, cores=%d)...\n",
              nrow(df_train), p, ntree, mtry, nodesize, n_cores))
  
  fit <- ltrcrrf(
    formula  = form,
    data     = df_train,
    ntree    = as.integer(ntree),
    mtry     = as.integer(mtry),
    nodesize = as.integer(nodesize),
    nsplit   = as.integer(nsplit),
    trace    = FALSE
  )
  
  # Add dummy response columns required by predictProb.ltrcrrf's formula check
  df_test <- as.data.frame(X_test)
  colnames(df_test) <- feat_names
  df_test$L     <- 0.0
  df_test$y     <- max(ts_grid) + 1.0
  df_test$delta <- 1.0
  
  n_test <- nrow(df_test)
  n_grid <- length(ts_grid)
  S_ts_test <- matrix(NA_real_, nrow = n_grid, ncol = n_test)
  
  starts <- seq(1L, n_test, by = as.integer(batch_size))
  for (s in starts) {
    e <- min(s + as.integer(batch_size) - 1L, n_test)
    idx <- s:e
    pred <- predictProb(
      object    = fit,
      newdata   = df_test[idx, , drop = FALSE],
      time.eval = ts_grid
    )
    probs <- as.matrix(pred$survival.probs)
    if (nrow(probs) == length(idx) && ncol(probs) == n_grid) {
      probs <- t(probs)
    }
    # Forward-fill any trailing NAs if ts_grid extends past the 30k subsample's max time
    if (anyNA(probs)) {
      for (j in seq_len(ncol(probs))) {
        col_vals <- probs[, j]
        if (anyNA(col_vals)) {
          if (is.na(col_vals[1L])) col_vals[1L] <- 1.0
          for (r in 2L:length(col_vals)) {
            if (is.na(col_vals[r])) col_vals[r] <- col_vals[r - 1L]
          }
          probs[, j] <- col_vals
        }
      }
    }
    S_ts_test[, idx] <- probs
    cat(sprintf("  Predicted %d / %d test observations\n", e, n_test))
  }
  
  return(S_ts_test)
}
library(survival)
library(Rcpp)

sourceCpp("./Cstat.cpp")

H <- function(a, time, start, event) {
  km <- survfit(Surv(start, time, event) ~ 1, timefix = FALSE)
  start_sorted <- sort(start)
  s_start <- approx(km$time, km$surv, xout = start_sorted,
                    method = "constant", f = 0, yleft = 1, rule = 2)$y
  w <- 1 / s_start
  h <- numeric(length(a))
  for (i in seq_along(a)) {
    h[i] <- sum(w * (start_sorted <= a[i])) / sum(w)
  }
  return(h)
}

K <- function(start, time, event) {
  e <- ecdf(start)
  Q <- survfit(Surv(time - start, 1 - event) ~ 1)
  Q.sum <- summary(Q)
  Q.hat <- Q.sum$surv
  t.cens <- Q.sum$time
  at_risk <- e(time) * length(time)
  n <- length(start)
  H.hat <- H(start, time, start, event)
  H.hat <- c(0, H.hat[order(start)])
  dH.hat <- H.hat[2:(n + 1)] - H.hat[1:n]
  f <- stepfun(t.cens, c(1, Q.hat))
  start.sorted <- sort(start)
  result <- numeric(length(time))
  for (i in seq_along(time)) {
    argument <- time[i] - start.sorted[1:at_risk[i]]
    result[i] <- sum(f(argument) * dH.hat[1:at_risk[i]])
  }
  return(result)
}

get_C <- function(time, start, risk, event, tau_a, tau_d) {
  ord <- order(time)
  start <- start[ord]
  risk <- risk[ord]
  event <- event[ord]
  time <- time[ord]
  H.vals <- rep(0, length(time))
  H.vals[event == 1] <- H(time[event == 1], time, start, event)
  K.vals <- K(start, time, event)
  c1 <- Cstat_Est_Cpp(time, risk, event)
  c2 <- Cstat_Est_T_Cpp(time, start, risk, event)
  c3 <- Cstat_Est_IPW_Cpp(time, start, risk, H.vals, event, tau_a)
  c4 <- Cstat_Est_IPW2_Cpp(time, start, risk, K.vals, event, tau_a, tau_d)
  return(c(c1, c2, c3, c4))
}
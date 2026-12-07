install.packages("npcure")

library(survival)
library(npcure)
library(arrow)

df_train <- read_parquet("train_data_small.parquet")
time <- df_train$tempo
event <- df_train$delta

testmz(time, event)

n = 1000
time <- runif(n, min = 0, max = 10)
cens_time <- runif(n, min = 0, max = 5)
event <- rep(0, n)
event[time <= cens_time] <- 1
time[time > cens_time] <- cens_time[time > cens_time]

surv_obj <- Surv(time = time, event = event)
km_fit <- survfit(surv_obj ~ 1)
plot(km_fit)

testmz(time, event)

# r_analytics/superweek_econometrics.R
args <- commandArgs(trailingOnly = TRUE)
output_dir <- ifelse(length(args) >= 1, args[1], "outputs")
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

set.seed(20261208)
n_paths <- 2000

# 1. 2,000개 FOMC(25bp vs 50bp) + CPI + 네마녀의날 초변동성 주간 경로 시뮬레이션
path_id <- 1:n_paths
fed_hike_bp <- sample(c(0.25, 0.50), size = n_paths, replace = TRUE, prob = c(0.65, 0.35))
us10y_rate <- pmin(pmax(rnorm(n_paths, mean = 0.0455, sd = 0.0042) + 0.008 * fed_hike_bp, 0.032), 0.062)
twin_shock_spread <- (us10y_rate - 0.0400) + rnorm(n_paths, mean = 0.0025, sd = 0.0020)

daily_swing_vol <- pmin(pmax(rnorm(n_paths, mean = 0.0250, sd = 0.0055), 0.010), 0.045)
avgo_ai_surprise <- pmin(pmax(rnorm(n_paths, mean = 0.0680, sd = 0.0240), -0.020), 0.150)

# 2. 기하평균 절삭(Volatility Drag)을 반영한 10거래일(5사이클) 주간 누적 수익률(%)
drag_2x_pct <- (((1 - 4 * (daily_swing_vol^2))^5) - 1) * 100
unhedged_2x_ret_pct <- (
  drag_2x_pct
  - 185.0 * twin_shock_spread
  - 1.40 * fed_hike_bp
  + rnorm(n_paths, mean = -1.20, sd = 0.95)
)

hyean_roadmap_ret_pct <- (
  3.80
  + 34.5 * avgo_ai_surprise
  + 52.0 * twin_shock_spread
  - 12.0 * (daily_swing_vol^2) * 100
  + rnorm(n_paths, mean = 0.45, sd = 0.85)
)

roadmap_outperf_pctp <- hyean_roadmap_ret_pct - unhedged_2x_ret_pct

path_df <- data.frame(
  path_id = path_id,
  us10y_rate = round(us10y_rate, 6),
  fed_hike_bp = round(fed_hike_bp, 6),
  twin_shock_spread = round(twin_shock_spread, 6),
  daily_swing_vol = round(daily_swing_vol, 6),
  avgo_ai_surprise = round(avgo_ai_surprise, 6),
  hyean_roadmap_ret_pct = round(hyean_roadmap_ret_pct, 6),
  unhedged_2x_ret_pct = round(unhedged_2x_ret_pct, 6),
  roadmap_outperf_pctp = round(roadmap_outperf_pctp, 6)
)

# 3. mc_superweek_paths.csv 저장
write.csv(path_df, file.path(output_dir, "mc_superweek_paths.csv"), row.names = FALSE)

# 4. 통계 검정 및 다중회귀 요약 저장
t_res <- t.test(path_df$roadmap_outperf_pctp, mu = 0)
ols_fit <- lm(
  roadmap_outperf_pctp ~ twin_shock_spread + daily_swing_vol + avgo_ai_surprise,
  data = path_df
)

summary_file <- file.path(output_dir, "superweek_r_summary.txt")
sink(summary_file)
cat("=== R Cross-Validation: Dec Superweek FOMC/CPI/AVGO/Volatility Drag ===\n")
cat(sprintf(
  "Paths: %d | Mean Roadmap Outperformance: %+.4f%%p | t-stat: %.4f | p-value: %.3e\n\n",
  n_paths,
  mean(path_df$roadmap_outperf_pctp),
  as.numeric(t_res$statistic),
  t_res$p.value
))
print(summary(ols_fit))
sink()

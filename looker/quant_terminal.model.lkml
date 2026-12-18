connection: "quant_postgres"

include: "/views/*.view.lkml"

explore: equity_screener {
  label: "Multi-Factor Equity Screener"
  description: "Explore 20 blue-chip equities across Value, Quality, Momentum, Beta, and Sharpe metrics."
}

view: equity_screener {
  sql_table_name: quant.asset_screener ;;

  dimension: ticker {
    primary_key: yes
    type: string
    sql: ${TABLE}.ticker ;;
  }

  dimension: sector {
    type: string
    sql: ${TABLE}.sector ;;
  }

  dimension: company_name {
    type: string
    sql: ${TABLE}.company_name ;;
  }

  measure: avg_annual_return_pct {
    type: average
    value_format_name: decimal_2
    sql: ${TABLE}.ann_return_pct ;;
  }

  measure: avg_sharpe {
    type: average
    value_format_name: decimal_2
    sql: ${TABLE}.sharpe ;;
  }

  measure: avg_qvm_alpha {
    type: average
    value_format_name: decimal_3
    sql: ${TABLE}.qvm_alpha_score ;;
  }

  measure: total_market_cap_lakh_cr {
    type: sum
    value_format_name: decimal_1
    sql: ${TABLE}.mcap_lakh_cr ;;
  }
}

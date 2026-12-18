// ============================================================================
// Power Query (M) Automated Multi-Table Ingestion & Date Dimension Script
// Update `DataFolder` to your local clone's `data/processed` path.
// ============================================================================

let
    DataFolder = "C:\Users\nisht\.gemini\antigravity\scratch\quant-portfolio-intelligence\data\processed\",

    LoadCsv = (FileName as text) as table =>
        let
            Raw = Csv.Document(File.Contents(DataFolder & FileName), [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),
            Promoted = Table.PromoteHeaders(Raw, [PromoteAllScalars=true])
        in
            Promoted,

    // Dimension & Fact tables
    Screener = Table.TransformColumnTypes(
        LoadCsv("asset_screener.csv"),
        {{"ann_return_pct", type number}, {"ann_vol_pct", type number}, {"sharpe", type number}, {"beta", type number}, {"pe_ratio", type number}, {"roe_pct", type number}, {"qvm_alpha_score", type number}}
    ),

    BacktestLeaderboard = LoadCsv("backtest_leaderboard.csv"),
    Regimes = LoadCsv("regime_timeline.csv"),
    Options30D = LoadCsv("options_chain_30d.csv"),
    YieldCurve = LoadCsv("yield_curve_nelson_siegel.csv"),
    ComponentVaR = LoadCsv("component_var.csv"),

    // Calendar Date Dimension (2021-01-01 to 2026-12-31)
    StartDate = #date(2021, 1, 1),
    EndDate = #date(2026, 12, 31),
    DayCount = Duration.Days(EndDate - StartDate) + 1,
    DateList = List.Dates(StartDate, DayCount, #duration(1, 0, 0, 0)),
    DimDate = Table.TransformColumnTypes(
        Table.FromList(DateList, Splitter.SplitByNothing(), {"Date"}),
        {{"Date", type date}}
    ),
    WithYear = Table.AddColumn(DimDate, "Year", each Date.Year([Date]), Int64.Type),
    WithQuarter = Table.AddColumn(WithYear, "Quarter", each "Q" & Text.From(Date.QuarterOfYear([Date])), type text),
    WithMonth = Table.AddColumn(WithQuarter, "Month", each Date.MonthName([Date]), type text)
in
    WithMonth

"""
tests/fixtures/sample_data.py — 已知输入/期望输出的测试数据
数值选择使得手工计算可验证
"""

# ── 健康公司（各模型应判 Low Risk）──────────────────────────
HEALTHY_DATA = {
    # 利润表
    "net_income": 1000, "net_income_prev": 800,
    "revenue": 8000, "revenue_prev": 7000,
    "cogs": 5000, "cogs_prev": 4600,
    "pretax_income": 1200,
    "finance_expense": 50,
    "operating_profit": 1400,
    "selling_expense": 400, "selling_expense_prev": 380,
    "admin_expense": 400, "admin_expense_prev": 370,
    "rd_expense": 200, "rd_expense_prev": 180,
    # 资产负债表
    "total_assets": 10000, "total_assets_prev": 9000,
    "total_equity": 6000,
    "total_liabilities": 4000,
    "current_assets": 5000, "current_liabilities": 2000,
    "current_assets_prev": 4500, "current_liabilities_prev": 2100,
    "retained_earnings": 3000,
    "long_term_debt": 1500, "long_term_debt_prev": 1800,
    "ppe": 3000, "ppe_prev": 2800,
    "accounts_receivable": 1500, "accounts_receivable_prev": 1400,
    "depreciation": 400, "depreciation_prev": 350,
    "inventory": 1000,
    "shares_outstanding": 100, "shares_outstanding_prev": 100,
    "short_term_debt": 500,
    # 现金流量表
    "cfo": 1200,
    "cfi": -600, "cfi_prev": -500,
    "cff": -300,
    # 派生字段
    "ebit": 1250,
    "sga_expense": 800, "sga_expense_prev": 750,
    "market_cap": 12000,
    "capex": 500, "capex_prev": 400,
    "impairment": 0,
}

# ── 陷入困境的公司（各模型应判 High Risk）──────────────────
DISTRESSED_DATA = {
    # 利润表
    "net_income": -500, "net_income_prev": -300,
    "revenue": 5000, "revenue_prev": 6000,
    "cogs": 5500, "cogs_prev": 5000,
    "pretax_income": -600,
    "finance_expense": 200,
    "operating_profit": -800,
    "selling_expense": 600, "selling_expense_prev": 500,
    "admin_expense": 600, "admin_expense_prev": 500,
    "rd_expense": 0, "rd_expense_prev": 50,
    # 资产负债表
    "total_assets": 10000, "total_assets_prev": 9500,
    "total_equity": 1000,
    "total_liabilities": 9000,
    "current_assets": 2000, "current_liabilities": 8000,
    "current_assets_prev": 2500, "current_liabilities_prev": 7000,
    "retained_earnings": -2000,
    "long_term_debt": 5000, "long_term_debt_prev": 4000,
    "ppe": 2000, "ppe_prev": 2500,
    "accounts_receivable": 3000, "accounts_receivable_prev": 2000,
    "depreciation": 200, "depreciation_prev": 300,
    "inventory": 3000,
    "shares_outstanding": 150, "shares_outstanding_prev": 100,
    "short_term_debt": 3000,
    # 现金流量表
    "cfo": -800,
    "cfi": -100, "cfi_prev": -300,
    "cff": 500,
    # 派生字段
    "ebit": -400,
    "sga_expense": 1200, "sga_expense_prev": 1000,
    "market_cap": 2000,
    "capex": 100, "capex_prev": 300,
    "impairment": 100,
}

# ── 全零数据（边界测试）─────────────────────────────────────
ZERO_DATA = {
    "net_income": 0, "net_income_prev": 0,
    "revenue": 0, "revenue_prev": 0,
    "cogs": 0, "cogs_prev": 0,
    "pretax_income": 0, "finance_expense": 0,
    "operating_profit": 0,
    "selling_expense": 0, "selling_expense_prev": 0,
    "admin_expense": 0, "admin_expense_prev": 0,
    "rd_expense": 0, "rd_expense_prev": 0,
    "total_assets": 0, "total_assets_prev": 0,
    "total_equity": 0, "total_liabilities": 0,
    "current_assets": 0, "current_liabilities": 0,
    "current_assets_prev": 0, "current_liabilities_prev": 0,
    "retained_earnings": 0,
    "long_term_debt": 0, "long_term_debt_prev": 0,
    "ppe": 0, "ppe_prev": 0,
    "accounts_receivable": 0, "accounts_receivable_prev": 0,
    "depreciation": 0, "depreciation_prev": 0,
    "inventory": 0,
    "shares_outstanding": 0, "shares_outstanding_prev": 0,
    "short_term_debt": 0,
    "cfo": 0, "cfi": 0, "cfi_prev": 0, "cff": 0,
    "ebit": 0,
    "sga_expense": 0, "sga_expense_prev": 0,
    "market_cap": 0,
    "capex": 0, "capex_prev": 0,
    "impairment": 0,
}

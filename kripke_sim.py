import numpy as np
import pandas as pd


# 案例一：法学
# 模态结构：M = (W_act, W_norm, R_act, R_norm, I, V_act, V_norm)

def simulate_law_exclusionary_rule():
    print("开始运行法学领域仿真：非法证据排除与紧急例外...")
    # 1. 初始化先验参数
    N = 4000
    P_illeg = 0.15
    P_innocent = 0.30
    Theta_illeg = 0.5
    Convict_threshold = 0.6
    Theta_excep_list = np.arange(0.0, 1.1, 0.1)

    # 第一阶段：生成案件的客观物理事实 (W_act)
    # 现实层中的必然或偶然事实
    illeg_real = np.random.binomial(1, P_illeg, N)
    innocent_real = np.random.binomial(1, P_innocent, N)

    # 紧急情况的发生受事实层约束
    emg_real = np.zeros(N)
    for i in range(N):
        if illeg_real[i] == 1:
            emg_real[i] = np.random.binomial(1, 0.25)
        else:
            emg_real[i] = np.random.binomial(1, 0.01)

    # 证据强度 s (使用 Beta 分布来模拟 0-1 之间的强度)
    s_evidence = np.random.beta(2, 2, N)

    # 第二阶段：模拟法官的主观认知 (认知可及性)
    noise_illeg = np.random.normal(0, 0.1, N)
    score_illeg = 0.55 * illeg_real + 0.2 + noise_illeg
    is_illeg_found = score_illeg >= Theta_illeg  # 法院认定存在非法搜查

    noise_emg = np.random.normal(0, 0.1, N)
    score_emg = 1.2 * emg_real + 1.0 * s_evidence + noise_emg
    emg_evaluation = 1 / (1 + np.exp(-score_emg))  # Sigmoid 激活函数映射为概率

    results = []

    # 第三阶段：证据规则适用与动态门槛 (规范层的可及关系 R_norm)
    for theta_excep in Theta_excep_list:
        admitted = np.zeros(N, dtype=bool)
        convicted = np.zeros(N, dtype=bool)

        for i in range(N):
            if not is_illeg_found[i]:
                # 路径 A：未认定非法，跨层映射直接到达采纳世界
                admitted[i] = (s_evidence[i] >= 0.2)
            else:
                # 路径 B：认定非法，触发紧急例外映射 I(v, u')
                admitted[i] = (emg_evaluation[i] >= theta_excep)

            # 定罪判定：被合法采纳且达到定罪门槛
            convicted[i] = admitted[i] and (s_evidence[i] >= Convict_threshold)

        # 第四阶段：指标统计
        results.append({
            "例外门槛(θ_excep)": round(theta_excep, 1),
            "证据采纳率": np.mean(admitted),
            "总体定罪率": np.mean(convicted),
            "错误定罪率": np.sum(convicted & innocent_real) / N,
            "非法搜查识别率": np.mean(is_illeg_found)
        })

    df_law = pd.DataFrame(results)
    print("\n法学仿真结果表：")
    print(df_law.to_string(index=False))
    return df_law



# 案例二：经济学 - 企业投资与宏观经济危机
# 模态合成谬误演示：个体现实可能性 ◇_ind 加总为宏观必然性 □_mac

def simulate_econ_investment_crisis():
    print("\n" + "=" * 50)
    print("开始运行经济学领域仿真：企业投资与经济危机...")
    # 1. 设定宏观与微观参数
    N = 1000
    C = 50000
    Invest_Size = 100
    Profit_Rate = 0.20
    Loss_Rate = 0.50
    P_invest_list = [0.2, 0.4, 0.5, 0.7, 0.9]  # 简化显示文中的几个关键点
    T = 100

    results = []

    for p_invest in P_invest_list:
        total_crisis_count = 0
        accumulated_profit = 0
        total_investment_history = []

        for cycle in range(T):
            # 第一阶段：微观个体层行动 (W_ind)
            is_investing = np.random.binomial(1, p_invest, N)
            total_investment = np.sum(is_investing) * Invest_Size
            total_investment_history.append(total_investment)

            # 第二阶段：宏观系统聚合逻辑 (Agg 函数)
            is_crisis = False
            market_status = ""

            if total_investment < 0.5 * C:
                market_status = "安全"
            elif total_investment <= 0.8 * C:
                market_status = "繁荣"
            elif total_investment <= C:
                market_status = "相变"
                # 临界区间的随机触发：容量边缘的微观摩擦导致小概率危机
                is_crisis = np.random.rand() < 0.05
            else:
                market_status = "崩溃/毁灭"
                is_crisis = True  # 越过绝对物理界限，危机必然发生 (□_mac Crisis)

            # 第三阶段：跨层向下结算损益
            if is_crisis:
                total_crisis_count += 1
                current_profit = -(total_investment * Loss_Rate)
            else:
                current_profit = total_investment * Profit_Rate

            accumulated_profit += current_profit

        # 第四阶段：核心指标统计
        mean_investment = np.mean(total_investment_history)
        crisis_freq = total_crisis_count / T
        avg_profit_per_firm = accumulated_profit / (T * N)

        # 确定展示的最终状态
        final_status = "安全"
        if crisis_freq > 0.9:
            final_status = "毁灭" if p_invest == 0.9 else "崩溃"
        elif crisis_freq > 0.3:
            final_status = "相变"
        elif mean_investment > 0.5 * C:
            final_status = "繁荣"

        results.append({
            "企业投资概率(p_invest)": p_invest,
            "总投资额": mean_investment,
            "危机爆发频率": crisis_freq,
            "企业平均利润": round(avg_profit_per_firm, 2),
            "市场状态": final_status
        })

    df_econ = pd.DataFrame(results)
    print("\n经济学仿真结果表：")
    print(df_econ.to_string(index=False))
    return df_econ


if __name__ == "__main__":
    simulate_law_exclusionary_rule()
    simulate_econ_investment_crisis()
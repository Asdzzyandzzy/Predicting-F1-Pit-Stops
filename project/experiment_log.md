# Experiment Log

Experiment ID: final_clean_summary
Hypothesis: 汇总本轮自优化结果，明确最终选择依据。
Changes: 最终采用 LightGBM + 基础业务特征 + 频率编码，不使用 OOF target encoding 和 group stats；用五个 seed 的测试预测平均生成最终提交。
CV strategy: 以 Race+Year GroupKFold 为最终选择标准；StratifiedKFold AUC=0.949653 明显高于 GroupKFold，因此判定为过乐观诊断，不用于选择最终模型。
CV score: 最佳单 seed GroupKFold OOF AUC=0.933085；多 seed 单独复跑 AUC=[0.933085, 0.932884, 0.932801, 0.932780, 0.932794]，均值=0.932869，标准差=0.000114。
OOF diagnostics: 最佳单 seed OOF logloss=0.256220，OOF 预测均值=0.188535，正样本预测均值=0.574474，负样本预测均值=0.092663；正负样本区分清晰。
LB score if available: N/A
Improved?: Saved as final
Reason: 低风险基础特征在分组 CV 下最稳；group stats、XGBoost、CatBoost+OOF TE 均未超过当前最佳，且 TE 属于高风险方向。
Next action: 提交 outputs/submissions/submission.csv。

本日志记录每轮实验的假设、验证策略、OOF 诊断和下一步行动。默认指标假设为 ROC AUC，因为目标 `PitNextLap` 是二分类概率提交；如果 Kaggle 页面显示不同指标，需要同步更新配置和日志。

Experiment ID: 20260513_014752_baseline_lgbm_group
Hypothesis: LightGBM 加基础进站业务特征，在 Race+Year 分组 CV 下建立可靠 baseline。
Changes: feature_version=basic_freq_v1, model=lightgbm, params={'n_estimators': 900, 'learning_rate': 0.045, 'num_leaves': 48, 'min_child_samples': 60, 'subsample': 0.9, 'colsample_bytree': 0.9, 'reg_lambda': 3.0}
CV strategy: group_race_year folds=5 scores=[0.9308923920660025, 0.928694817386363, 0.9432313706976828, 0.9338529958587206, 0.924014725446405]
CV score: AUC=0.932674, fold_mean=0.932137, fold_std=0.006409
OOF diagnostics: {'auc': 0.9326739192124687, 'logloss': 0.25677410264999506, 'pred_mean': 0.189587284211834, 'pred_std': 0.2762384470514291, 'positive_pred_mean': 0.5761501888493564, 'negative_pred_mean': 0.09356059215809448, 'fold_logloss': [0.2687612367426091, 0.29092113043243506, 0.23563022419219704, 0.23739030064252561, 0.2513427150695247]}
LB score if available: N/A
Improved?: Yes
Reason: 分组 CV AUC 高于历史最佳，保存为当前最佳。
Next action: 继续测试互补模型或多 seed 融合。
Experiment ID: 20260513_020246_lgbm_group_stats
Hypothesis: 加入非目标 group stats，让模型理解车手、赛道、轮胎组合的典型环境差异。
Changes: feature_version=basic_freq_groupstats_v1, model=lightgbm, params={'n_estimators': 1000, 'learning_rate': 0.04, 'num_leaves': 64, 'min_child_samples': 50, 'subsample': 0.9, 'colsample_bytree': 0.85, 'reg_lambda': 4.0}
CV strategy: group_race_year folds=5 scores=[0.9315079195383559, 0.929664588923369, 0.9434064432108493, 0.9321026966946353, 0.9219170757941577]
CV score: AUC=0.932462, fold_mean=0.931720, fold_std=0.006886
OOF diagnostics: {'auc': 0.9324618022127669, 'logloss': 0.2575951467628214, 'pred_mean': 0.18842646637981414, 'pred_std': 0.27683077692137337, 'positive_pred_mean': 0.5748106063754883, 'negative_pred_mean': 0.09244418152864617, 'fold_logloss': [0.26682718635712055, 0.2895951553427581, 0.23683956450642973, 0.24040634178755033, 0.25447844004511855]}
LB score if available: N/A
Improved?: No
Reason: 未超过历史最佳 0.932674，保留现有最佳提交。
Next action: 关闭本改动，换一个更独立的方向。
Experiment ID: 20260513_020450_xgb_group_stats
Hypothesis: 用 XGBoost 验证树模型差异；如果 OOF 误差互补，后续可做融合。
Changes: feature_version=basic_freq_groupstats_v1, model=xgboost, params={'n_estimators': 800, 'learning_rate': 0.04, 'max_depth': 5, 'min_child_weight': 12, 'subsample': 0.9, 'colsample_bytree': 0.85, 'reg_lambda': 3.0}
CV strategy: group_race_year folds=5 scores=[0.931451330232605, 0.92875772738642, 0.9421811052134155, 0.9297776291840582, 0.9188852842429058]
CV score: AUC=0.931073, fold_mean=0.930211, fold_std=0.007422
OOF diagnostics: {'auc': 0.9310732615237345, 'logloss': 0.2591230995714169, 'pred_mean': 0.19027317139425334, 'pred_std': 0.27416952485403284, 'positive_pred_mean': 0.571573854710528, 'negative_pred_mean': 0.09555367591905753, 'fold_logloss': [0.2663094620309958, 0.29010882436592716, 0.23721731339122237, 0.24460102687061216, 0.25755217842413963]}
LB score if available: N/A
Improved?: No
Reason: 未超过历史最佳 0.932674，保留现有最佳提交。
Next action: 关闭本改动，换一个更独立的方向。
Experiment ID: 20260513_020629_catboost_te
Hypothesis: CatBoost 加 OOF target encoding 捕捉类别历史进站倾向，并用分组 CV 做泄漏保护。
Changes: feature_version=basic_freq_groupstats_oofte_v1, model=catboost, params={'iterations': 900, 'learning_rate': 0.045, 'depth': 6, 'l2_leaf_reg': 6.0}
CV strategy: group_race_year folds=5 scores=[0.931091148701301, 0.9225365451535281, 0.9427358360423449, 0.9322636702708602, 0.9195461663545258]
CV score: AUC=0.930564, fold_mean=0.929635, fold_std=0.008159
OOF diagnostics: {'auc': 0.930563519424882, 'logloss': 0.26062485185771006, 'pred_mean': 0.18915185577050647, 'pred_std': 0.2661437122106416, 'positive_pred_mean': 0.5587309021352238, 'negative_pred_mean': 0.09734415035175284, 'fold_logloss': [0.2681948785496066, 0.3015323929040626, 0.23538961474923323, 0.24068089597270467, 0.257550952848001]}
LB score if available: N/A
Improved?: No
Reason: 未超过历史最佳 0.932674，保留现有最佳提交。
Next action: 关闭本改动，换一个更独立的方向。
Experiment ID: 20260513_022515_lgbm_basic_tune1
Hypothesis: LightGBM 基础特征微调：增加树数、降低学习率、增大叶子数，测试是否能提升分组泛化。
Changes: feature_version=basic_freq_v1, model=lightgbm, params={'n_estimators': 1400, 'learning_rate': 0.032, 'num_leaves': 80, 'min_child_samples': 45, 'subsample': 0.88, 'colsample_bytree': 0.88, 'reg_lambda': 5.0}
CV strategy: group_race_year folds=5 scores=[0.9312567860937581, 0.927871839960852, 0.9433728955969003, 0.9343723944238841, 0.9240970400955373]
CV score: AUC=0.932727, fold_mean=0.932194, fold_std=0.006555
OOF diagnostics: {'auc': 0.9327268143774845, 'logloss': 0.2570648157363488, 'pred_mean': 0.18818820398129818, 'pred_std': 0.27674018666904465, 'positive_pred_mean': 0.5752161476368964, 'negative_pred_mean': 0.09204599086217452, 'fold_logloss': [0.2689911370788467, 0.29259602234189275, 0.235659398588919, 0.23651785951838528, 0.2517419136379926]}
LB score if available: N/A
Improved?: Yes
Reason: 分组 CV AUC 高于历史最佳，保存为当前最佳。
Next action: 继续测试互补模型或多 seed 融合。
Experiment ID: 20260513_022704_lgbm_basic_tune2_regularized
Hypothesis: LightGBM 基础特征微调2：更强叶子约束和正则，测试是否降低 fold 方差。
Changes: feature_version=basic_freq_v1, model=lightgbm, params={'n_estimators': 1300, 'learning_rate': 0.034, 'num_leaves': 56, 'min_child_samples': 90, 'subsample': 0.86, 'colsample_bytree': 0.9, 'reg_lambda': 8.0, 'reg_alpha': 0.3}
CV strategy: group_race_year folds=5 scores=[0.931263697112512, 0.9285129835101068, 0.9428987404508121, 0.9339523370140019, 0.9248442890703262]
CV score: AUC=0.932848, fold_mean=0.932294, fold_std=0.006100
OOF diagnostics: {'auc': 0.9328477221944556, 'logloss': 0.25673369568869125, 'pred_mean': 0.18857895667162836, 'pred_std': 0.2762830240292502, 'positive_pred_mean': 0.5752115773905393, 'negative_pred_mean': 0.09253494633773736, 'fold_logloss': [0.26819019682444933, 0.29176688130539036, 0.23662820504645932, 0.23710943652200403, 0.25015118705582307]}
LB score if available: N/A
Improved?: Yes
Reason: 分组 CV AUC 高于历史最佳，保存为当前最佳。
Next action: 继续测试互补模型或多 seed 融合。
Experiment ID: 20260513_022829_lgbm_tune2_stratified_check
Hypothesis: 验证体系对照：同一低风险 LightGBM 用 StratifiedKFold，检查普通随机切分是否过乐观。
Changes: feature_version=basic_freq_v1, model=lightgbm, params={'n_estimators': 1300, 'learning_rate': 0.034, 'num_leaves': 56, 'min_child_samples': 90, 'subsample': 0.86, 'colsample_bytree': 0.9, 'reg_lambda': 8.0, 'reg_alpha': 0.3}
CV strategy: stratified folds=5 scores=[0.9505779936814546, 0.9486876529209846, 0.9498023993319692, 0.9491007149387056, 0.9501283678339227]
CV score: AUC=0.949653, fold_mean=0.949659, fold_std=0.000684
OOF diagnostics: {'auc': 0.9496531164849177, 'logloss': 0.22434400229509635, 'pred_mean': 0.19882675437818378, 'pred_std': 0.29626530516733923, 'positive_pred_mean': 0.6435327890956719, 'negative_pred_mean': 0.08835663699767955, 'fold_logloss': [0.2225819238446305, 0.22640896657038218, 0.2239435399272846, 0.22541550619973416, 0.2233700749334503]}
LB score if available: N/A
Improved?: Yes
Reason: 分组 CV AUC 高于历史最佳，保存为当前最佳。
Next action: 继续测试互补模型或多 seed 融合。
Experiment ID: 20260513_023137_lgbm_basic_tune3_more_regularized
Hypothesis: LightGBM 基础特征微调3：进一步减小叶子数、加大 min_child_samples，测试更保守模型是否更稳。
Changes: feature_version=basic_freq_v1, model=lightgbm, params={'n_estimators': 1500, 'learning_rate': 0.03, 'num_leaves': 40, 'min_child_samples': 120, 'subsample': 0.86, 'colsample_bytree': 0.9, 'reg_lambda': 10.0, 'reg_alpha': 0.5}
CV strategy: group_race_year folds=5 scores=[0.9316881936819141, 0.9284341700780187, 0.9429976733886828, 0.9340490733951303, 0.9250697039109462]
CV score: AUC=0.932932, fold_mean=0.932448, fold_std=0.006083
OOF diagnostics: {'auc': 0.9329324978717082, 'logloss': 0.25641389020033, 'pred_mean': 0.18903690645742205, 'pred_std': 0.27578622693582455, 'positive_pred_mean': 0.5751460250252955, 'negative_pred_mean': 0.09312294010665537, 'fold_logloss': [0.2672158315416328, 0.29172841012911677, 0.23645233298892407, 0.23682872494528928, 0.25002395604919936]}
LB score if available: N/A
Improved?: Yes
Reason: 分组 CV AUC 高于历史最佳，保存为当前最佳。
Next action: 继续测试互补模型或多 seed 融合。
Experiment ID: 20260513_023310_lgbm_basic_tune4_neighbor
Hypothesis: LightGBM 基础特征微调4：在 tune3 附近略增复杂度，检查最佳点是否在更强/更弱正则之间。
Changes: feature_version=basic_freq_v1, model=lightgbm, params={'n_estimators': 1600, 'learning_rate': 0.028, 'num_leaves': 48, 'min_child_samples': 110, 'subsample': 0.86, 'colsample_bytree': 0.88, 'reg_lambda': 10.0, 'reg_alpha': 0.5}
CV strategy: group_race_year folds=5 scores=[0.9315460198100277, 0.9286448204879741, 0.9434054814691621, 0.9344510114937447, 0.9250927141814682]
CV score: AUC=0.933085, fold_mean=0.932628, fold_std=0.006218
OOF diagnostics: {'auc': 0.9330854080245659, 'logloss': 0.2562200958796558, 'pred_mean': 0.18853476806365704, 'pred_std': 0.27555116806234975, 'positive_pred_mean': 0.5744737285630226, 'negative_pred_mean': 0.09266307094319945, 'fold_logloss': [0.26816428745328263, 0.29138839503765407, 0.23549534679929582, 0.23627780796214437, 0.2499532148302169]}
LB score if available: N/A
Improved?: Yes
Reason: 分组 CV AUC 高于历史最佳，保存为当前最佳。
Next action: 继续测试互补模型或多 seed 融合。
Experiment ID: 20260513_023502_lgbm_basic_tune5_complex_regularized
Hypothesis: LightGBM 基础特征微调5：略提高叶子数但保持强正则，测试是否还能捕捉额外非线性。
Changes: feature_version=basic_freq_v1, model=lightgbm, params={'n_estimators': 1700, 'learning_rate': 0.026, 'num_leaves': 64, 'min_child_samples': 100, 'subsample': 0.84, 'colsample_bytree': 0.86, 'reg_lambda': 12.0, 'reg_alpha': 0.7}
CV strategy: group_race_year folds=5 scores=[0.9320748247341515, 0.9280181345419085, 0.9433561636599465, 0.9342720877057702, 0.9244187324450267]
CV score: AUC=0.932946, fold_mean=0.932428, fold_std=0.006427
OOF diagnostics: {'auc': 0.9329457788943756, 'logloss': 0.2564696217408636, 'pred_mean': 0.18906609115906675, 'pred_std': 0.27666922157283397, 'positive_pred_mean': 0.5764034697595404, 'negative_pred_mean': 0.09284701082426944, 'fold_logloss': [0.2664690505473551, 0.29249602248150913, 0.23574526940874665, 0.23660199460350448, 0.25122264025186053]}
LB score if available: N/A
Improved?: No
Reason: 未超过历史最佳 0.933085，保留现有最佳提交。
Next action: 关闭本改动，换一个更独立的方向。
Experiment ID: 20260513_023723_lgbm_tune4_multiseed_42
Hypothesis: 最佳 tune4 低风险 LightGBM 多 seed 复跑，用平均预测降低方差。
Changes: feature_version=basic_freq_v1, model=lightgbm, params={'n_estimators': 1600, 'learning_rate': 0.028, 'num_leaves': 48, 'min_child_samples': 110, 'subsample': 0.86, 'colsample_bytree': 0.88, 'reg_lambda': 10.0, 'reg_alpha': 0.5}
CV strategy: group_race_year folds=5 scores=[0.9315460198100277, 0.9286448204879741, 0.9434054814691621, 0.9344510114937447, 0.9250927141814682]
CV score: AUC=0.933085, fold_mean=0.932628, fold_std=0.006218
OOF diagnostics: {'auc': 0.9330854080245659, 'logloss': 0.2562200958796558, 'pred_mean': 0.18853476806365704, 'pred_std': 0.27555116806234975, 'positive_pred_mean': 0.5744737285630226, 'negative_pred_mean': 0.09266307094319945, 'fold_logloss': [0.26816428745328263, 0.29138839503765407, 0.23549534679929582, 0.23627780796214437, 0.2499532148302169]}
LB score if available: N/A
Improved?: No
Reason: 未超过历史最佳 0.933085，保留现有最佳提交。
Next action: 关闭本改动，换一个更独立的方向。
Experiment ID: 20260513_023837_lgbm_tune4_multiseed_2024
Hypothesis: 最佳 tune4 低风险 LightGBM 多 seed 复跑，用平均预测降低方差。
Changes: feature_version=basic_freq_v1, model=lightgbm, params={'n_estimators': 1600, 'learning_rate': 0.028, 'num_leaves': 48, 'min_child_samples': 110, 'subsample': 0.86, 'colsample_bytree': 0.88, 'reg_lambda': 10.0, 'reg_alpha': 0.5}
CV strategy: group_race_year folds=5 scores=[0.9316916638153423, 0.928279025105816, 0.9431242468841495, 0.933657996159892, 0.9252132993782203]
CV score: AUC=0.932884, fold_mean=0.932393, fold_std=0.006095
OOF diagnostics: {'auc': 0.9328836508175922, 'logloss': 0.25655286172368325, 'pred_mean': 0.1888923876294141, 'pred_std': 0.27621744450944113, 'positive_pred_mean': 0.5755234811530553, 'negative_pred_mean': 0.09284875666847404, 'fold_logloss': [0.26744554253083047, 0.29177852955677, 0.23653350084979846, 0.2376416833321787, 0.24954398521050838]}
LB score if available: N/A
Improved?: No
Reason: 未超过历史最佳 0.933085，保留现有最佳提交。
Next action: 关闭本改动，换一个更独立的方向。
Experiment ID: 20260513_023951_lgbm_tune4_multiseed_3407
Hypothesis: 最佳 tune4 低风险 LightGBM 多 seed 复跑，用平均预测降低方差。
Changes: feature_version=basic_freq_v1, model=lightgbm, params={'n_estimators': 1600, 'learning_rate': 0.028, 'num_leaves': 48, 'min_child_samples': 110, 'subsample': 0.86, 'colsample_bytree': 0.88, 'reg_lambda': 10.0, 'reg_alpha': 0.5}
CV strategy: group_race_year folds=5 scores=[0.9313554584160904, 0.9280387934488971, 0.9432318553748922, 0.9342041665241464, 0.9246835967948368]
CV score: AUC=0.932801, fold_mean=0.932303, fold_std=0.006328
OOF diagnostics: {'auc': 0.9328009436372651, 'logloss': 0.2566955215668291, 'pred_mean': 0.18844307380301295, 'pred_std': 0.2752544637139611, 'positive_pred_mean': 0.5735506909188427, 'negative_pred_mean': 0.09277789198478427, 'fold_logloss': [0.2681302196652711, 0.29248535052405744, 0.23596542316076438, 0.2367315505747178, 0.2503474461128506]}
LB score if available: N/A
Improved?: No
Reason: 未超过历史最佳 0.933085，保留现有最佳提交。
Next action: 关闭本改动，换一个更独立的方向。
Experiment ID: 20260513_024109_lgbm_tune4_multiseed_777
Hypothesis: 最佳 tune4 低风险 LightGBM 多 seed 复跑，用平均预测降低方差。
Changes: feature_version=basic_freq_v1, model=lightgbm, params={'n_estimators': 1600, 'learning_rate': 0.028, 'num_leaves': 48, 'min_child_samples': 110, 'subsample': 0.86, 'colsample_bytree': 0.88, 'reg_lambda': 10.0, 'reg_alpha': 0.5}
CV strategy: group_race_year folds=5 scores=[0.9312441224350478, 0.9279641914215769, 0.943254412742805, 0.934196892953534, 0.924898070797467]
CV score: AUC=0.932780, fold_mean=0.932312, fold_std=0.006298
OOF diagnostics: {'auc': 0.9327801500694408, 'logloss': 0.25670428295350606, 'pred_mean': 0.18906223413589057, 'pred_std': 0.2762693409408963, 'positive_pred_mean': 0.5755618311924214, 'negative_pred_mean': 0.09305126841675677, 'fold_logloss': [0.26795507718558587, 0.2924613920352097, 0.23636789541643213, 0.2367500898165752, 0.25016863613548557]}
LB score if available: N/A
Improved?: No
Reason: 未超过历史最佳 0.933085，保留现有最佳提交。
Next action: 关闭本改动，换一个更独立的方向。
Experiment ID: 20260513_024227_lgbm_tune4_multiseed_10086
Hypothesis: 最佳 tune4 低风险 LightGBM 多 seed 复跑，用平均预测降低方差。
Changes: feature_version=basic_freq_v1, model=lightgbm, params={'n_estimators': 1600, 'learning_rate': 0.028, 'num_leaves': 48, 'min_child_samples': 110, 'subsample': 0.86, 'colsample_bytree': 0.88, 'reg_lambda': 10.0, 'reg_alpha': 0.5}
CV strategy: group_race_year folds=5 scores=[0.9310327664098959, 0.9284427011534113, 0.9437483724086783, 0.9341975294826156, 0.9241828039534408]
CV score: AUC=0.932794, fold_mean=0.932321, fold_std=0.006588
OOF diagnostics: {'auc': 0.9327940307917569, 'logloss': 0.2566483557161994, 'pred_mean': 0.18897480230256172, 'pred_std': 0.2760035930016414, 'positive_pred_mean': 0.5751529180008361, 'negative_pred_mean': 0.0930436962673759, 'fold_logloss': [0.26854078971839407, 0.2916592121522807, 0.2351499402478395, 0.23684628309667222, 0.25122555903917604]}
LB score if available: N/A
Improved?: No
Reason: 未超过历史最佳 0.933085，保留现有最佳提交。
Next action: 关闭本改动，换一个更独立的方向。
Experiment ID: multiseed_final
Hypothesis: 对当前最佳低风险 LightGBM tune4 做五 seed 平均，降低测试预测方差。
Changes: seeds=[42, 2024, 3407, 777, 10086], base_config=tune4
CV strategy: group_race_year
CV score: seed_scores=[0.9330854080245659, 0.9328836508175922, 0.9328009436372651, 0.9327801500694408, 0.9327940307917569], mean=0.932869, std=0.000114
OOF diagnostics: 每个 seed 的 OOF 已单独保存；最终提交使用测试预测平均。
LB score if available: N/A
Improved?: Saved as final
Reason: 多 seed 平均通常比单 seed 更稳定，且不引入高风险特征。
Next action: 提交 outputs/submissions/submission.csv

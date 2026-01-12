/*
 * Stanを活用したAnnealed Lagevin法
 *		1b: 過負荷（n > m）に対応
 *
 *	stan_Lang1b.stan
 */


functions {
	// 硬判定関数
	vector Q(vector z, 				int n, int COMPONENT_NUM, vector symb_real, vector BREAKS) {
		vector[n] x;
	
		for (j in 1:n){
					 if (z[j] < BREAKS[1]								){	x[j] = symb_real[						 1]; }
			else if (BREAKS[COMPONENT_NUM-1] <= z[j]){	x[j] = symb_real[COMPONENT_NUM]; }
			else{
				for (ct in 2:(COMPONENT_NUM-1)){ if ((BREAKS[ct-1] <= z[j]) && (z[j] < BREAKS[ct])){ x[j] = symb_real[ct]; break; } }
			}
		}
	
		return x;
	}

	// 対数スケーリング関数
	vector log_scaling(vector log_vector){
		return(log_vector - max(log_vector));
	}
}

data {
  int<lower=1>   				 	n;            		// 送信アンテナ本数*2
  int<lower=1>   				 	m;           		 	// 受信アンテナ本数*2
	int											min_n_m;					// n, mの最小値
  vector[m]		  				  y;            		// 観測値
	matrix[m, n]						H;								// チャネル行列
	vector[min_n_m]					s;								// チャネル行列の特異値分解（Σの対角要素）
	matrix[m, min_n_m]			U;								// チャネル行列の特異値分解（U）
//matrix[min_n_m, n]			V_t;							// チャネル行列の特異値分解（t(V)）
	matrix[      n, n]			V_t;							// チャネル行列の特異値分解（t(V)（フルサイズ））
	real										sigma_w2;					// 熱雑音電力
	real										sigma_0;					// 熱雑音電圧
	int											L;								// 熱浴段階
	vector[L]								sigma;						// 混合正規分布の標準偏差
	int											T;								// 更新ステップ数
	real										eps;							// ε
	real										tau;							// τ

	int<lower=1>   			 		COMPONENT_NUM;		// I/Q軸上の変調多値数
	vector[COMPONENT_NUM]		symb_real;				// シンボル位置
	vector[COMPONENT_NUM-1]	BREAKS;						// シンボル硬判定のための中点
}

transformed data {
	vector[min_n_m]					eta;
	eta = U' * y;
}

parameters {
	real<lower=0>						dummy;						// ダミーのパラメータ
}

model {																			// 空行→尤度に何の制約もない
}

generated quantities {
  vector[n]              chi;
  vector[n]              chi_prev;
  vector[n]              x;

  vector[n]              Lambda;
  vector[n]              w;

  vector[n]              log_pos;
  vector[n]              log_lik;
  vector[n]              log_pri_x;
  vector[COMPONENT_NUM]  exp_part;

  // 特異値ベクトルを n 次元に拡張（min_n_m+1 以降は 0）
  vector[n]              s_full;

  /* チャンピオン値と対数MLコスト */
  vector[n]              x_champ;
  real                   log_ML_cost_champ;


  // s_full の構築：1..min_n_m は s、それ以降は 0
  for (j in 1:n) {
    if (j <= min_n_m) {
      s_full[j] = s[j];
    } else {
      s_full[j] = 0;
    }
  }

  // 初期値（全次元）
  for (j in 1:n) {
    chi_prev[j] = uniform_rng(-1, 1);
  }

  // 温度ループ
  for (l in 1:L) {

    // ステップサイズ Λ_j（論文の式(19),(20) 相当）
    for (j in 1:n) {
      if (sigma[l] * s_full[j] <= sigma_0) {
        Lambda[j] =
          eps * square(sigma[l]) / square(sigma[L])
          * (1 - square(sigma[l] / sigma_0) * square(s_full[j]));
      } else {
        // s_full[j] = 0 のときは必ず上の分岐に入るので、ここでは 0 でない場合のみ
        Lambda[j] =
          eps / square(sigma[L])
          * (square(sigma[l]) - square(sigma_0 / s_full[j]));
      }
    }

    // ランジュバンステップ
    for (t in 1:T) {

      // ガウス雑音
      for (j in 1:n) {
        w[j] = normal_rng(0, 1);
      }

      // 尤度のスコア（log_lik）: j ≤ min_n_m のみ非ゼロ
      for (j in 1:n) {
        log_lik[j] = 0;
      }
      for (j in 1:min_n_m) {
        log_lik[j] =
          s_full[j]
          / fabs(square(sigma_0) - square(sigma[l] * s_full[j]))
          * (eta[j] - s_full[j] * chi_prev[j]);
      }

      // x 空間での事前スコア ∂/∂x log p(x)
      x = V_t' * chi_prev;
      for (j in 1:n) {
        exp_part = exp(
          log_scaling(-square(x[j] - symb_real) / (2 * square(sigma[l])))
        );
        log_pri_x[j] =
          (dot_product(symb_real, exp_part) / sum(exp_part) - x[j])
          / square(sigma[l]);
      }

      // 事前スコアを SVD 座標へ写像：V^T * ∇_x log p(x)
      {
        vector[n] V_logpri;
        V_logpri = V_t * log_pri_x;

        // 論文の式(22)：
        // s_j = 0         : 尤度スコア 0, 事前スコアのみ
        // σ0 ≥ σ_l s_j    : 尤度+事前
        // σ0 <  σ_l s_j   : 尤度のみ
        for (j in 1:n) {
          if (s_full[j] == 0) {
            log_pos[j] = V_logpri[j];
          } else if (sigma_0 >= sigma[l] * s_full[j]) {
            log_pos[j] = log_lik[j] + V_logpri[j];
          } else {  // sigma_0 < sigma[l] * s_full[j]
            log_pos[j] = log_lik[j];
          }
        }
      }

      // ランジュバン更新
      chi = chi_prev
            + Lambda .* log_pos
            + sqrt(2 * Lambda * tau) .* w;

      chi_prev = chi;
    } // t
  }   // l

  /* チャンピオン値 */
  x_champ = Q(V_t' * chi, n, COMPONENT_NUM, symb_real, BREAKS);
  log_ML_cost_champ =
    -dot_self(y - H * x_champ) / (2 * sigma_w2);  // ML コスト
}

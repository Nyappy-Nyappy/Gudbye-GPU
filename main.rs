use ndarray::prelude::*;
use rayon::prelude::*;
use rand::Rng;
use std::time::Instant;

// 迷路環境の定義
#[derive(Clone)]
struct MazeEnvironment {
    maze: Array2<i8>,
    agent_pos: (usize, usize),
    goal_pos: (usize, usize),
    size: usize,
    step_count: usize,
}

impl MazeEnvironment {
    fn new(size: usize) -> Self {
        let mut maze = Array2::ones((size, size));
        
        // シンプルな迷路（学習しやすい）
        for i in 1..size-1 {
            for j in 1..size-1 {
                maze[[i, j]] = 0;
            }
        }
        
        // 最小限の障害物
        if size >= 5 {
            maze[[2, 2]] = 1;
            maze[[2, 3]] = 1;
        }
        
        Self {
            maze,
            agent_pos: (1, 1),
            goal_pos: (size-2, size-2),
            size,
            step_count: 0,
        }
    }
    
    fn reset(&mut self) -> Array1<i8> {
        self.agent_pos = (1, 1);
        self.step_count = 0;
        self.get_state()
    }
    
    fn get_state(&self) -> Array1<i8> {
        let mut state = Array1::zeros(12); // 状態空間を拡張
        let (x, y) = self.agent_pos;
        
        // 位置情報（One-hot的なエンコーディング）
        state[0] = (x * 20) as i8;
        state[1] = (y * 20) as i8;
        
        // ゴールへの方向ベクトル
        let dx = (self.goal_pos.0 as i32 - x as i32) as f32;
        let dy = (self.goal_pos.1 as i32 - y as i32) as f32;
        let dist = (dx * dx + dy * dy).sqrt();
        
        if dist > 0.0 {
            state[2] = (dx / dist * 100.0) as i8;
            state[3] = (dy / dist * 100.0) as i8;
        }
        
        // 距離情報
        state[4] = (dist.min(5.0) * 20.0) as i8;
        
        // 4方向の移動可能性（壁チェック）
        state[5] = if x > 0 && self.maze[[x-1, y]] == 0 { 100 } else { -100 };
        state[6] = if x < self.size-1 && self.maze[[x+1, y]] == 0 { 100 } else { -100 };
        state[7] = if y > 0 && self.maze[[x, y-1]] == 0 { 100 } else { -100 };
        state[8] = if y < self.size-1 && self.maze[[x, y+1]] == 0 { 100 } else { -100 };
        
        // 現在位置の特徴
        state[9] = if x == 1 && y == 1 { 100 } else { 0 }; // スタート地点
        state[10] = ((x + y) * 10) as i8; // 位置の特徴
        state[11] = (self.step_count.min(50) * 2) as i8; // 経過時間
        
        state
    }
    
    fn step(&mut self, action: usize) -> (Array1<i8>, f32, bool) {
        let (old_x, old_y) = self.agent_pos;
        let old_dist = self.manhattan_distance();
        
        // アクション実行
        let (new_x, new_y) = match action {
            0 if old_x > 0 => (old_x - 1, old_y),           // 上
            1 if old_x < self.size - 1 => (old_x + 1, old_y), // 下
            2 if old_y > 0 => (old_x, old_y - 1),           // 左
            3 if old_y < self.size - 1 => (old_x, old_y + 1), // 右
            _ => (old_x, old_y),
        };
        
        // 報酬計算
        let mut reward = -0.05; // 基本的な時間ペナルティ
        
        if new_x != old_x || new_y != old_y {
            if self.maze[[new_x, new_y]] == 0 {
                self.agent_pos = (new_x, new_y);
                let new_dist = self.manhattan_distance();
                
                // 距離ベースの報酬
                reward += (old_dist - new_dist) as f32 * 0.5;
                
                // ゴール到達
                if self.agent_pos == self.goal_pos {
                    reward = 10.0;
                }
            } else {
                // 壁への衝突
                reward = -0.3;
            }
        } else {
            // 無効な行動
            reward = -0.2;
        }
        
        self.step_count += 1;
        let done = self.agent_pos == self.goal_pos;
        
        (self.get_state(), reward, done)
    }
    
    fn manhattan_distance(&self) -> i32 {
        (self.agent_pos.0 as i32 - self.goal_pos.0 as i32).abs() +
        (self.agent_pos.1 as i32 - self.goal_pos.1 as i32).abs()
    }
    
    fn render(&self) {
        println!("\n迷路状態 (Step: {}):", self.step_count);
        for i in 0..self.size {
            for j in 0..self.size {
                if (i, j) == self.agent_pos {
                    print!("A ");
                } else if (i, j) == self.goal_pos {
                    print!("G ");
                } else if self.maze[[i, j]] == 1 {
                    print!("# ");
                } else {
                    print!(". ");
                }
            }
            println!();
        }
    }
}

// 改良版Binary Quaternion Network（より豊かな表現）
#[derive(Clone)]
struct BinaryQuaternionNet {
    w1: Array2<i8>,
    w2: Array2<i8>,
    bias1: Array1<i8>,
    bias2: Array1<i8>,
}

impl BinaryQuaternionNet {
    fn new(input_dim: usize, hidden_dim: usize, output_dim: usize) -> Self {
        let mut rng = rand::thread_rng();
        
        // より多様な初期化（-3から3の範囲）
        let w1 = Array::from_shape_fn((input_dim, hidden_dim), 
            |_| rng.gen_range(-3..=3) as i8);
        let w2 = Array::from_shape_fn((hidden_dim, output_dim), 
            |_| rng.gen_range(-3..=3) as i8);
        
        let bias1 = Array::from_shape_fn(hidden_dim, |_| rng.gen_range(-2..=2) as i8);
        let bias2 = Array::from_shape_fn(output_dim, |_| rng.gen_range(-2..=2) as i8);
        
        Self { w1, w2, bias1, bias2 }
    }
    
    fn predict(&self, input: &Array1<i8>) -> Array1<f32> {
        // 入力の正規化
        let input_f32 = input.mapv(|x| x as f32 / 100.0);
        let w1_f32 = self.w1.mapv(|x| x as f32 / 3.0);
        let bias1_f32 = self.bias1.mapv(|x| x as f32 / 3.0);
        
        // 隠れ層
        let hidden = input_f32.dot(&w1_f32) + &bias1_f32;
        let hidden_act = hidden.mapv(|x| x.tanh()); // より滑らかな活性化
        
        // 出力層
        let w2_f32 = self.w2.mapv(|x| x as f32 / 3.0);
        let bias2_f32 = self.bias2.mapv(|x| x as f32 / 3.0);
        let output = hidden_act.dot(&w2_f32) + &bias2_f32;
        
        output * 5.0 // スケーリング
    }
    
    fn mutate(&mut self, mutation_rate: f32, mutation_strength: f32) {
        let mut rng = rand::thread_rng();
        
        // 重みの突然変異
        for i in 0..self.w1.shape()[0] {
            for j in 0..self.w1.shape()[1] {
                if rng.gen::<f32>() < mutation_rate {
                    let change = if rng.gen::<f32>() < mutation_strength {
                        rng.gen_range(-2..=2)
                    } else {
                        rng.gen_range(-1..=1)
                    };
                    self.w1[[i, j]] = (self.w1[[i, j]] + change).max(-5).min(5);
                }
            }
        }
        
        for i in 0..self.w2.shape()[0] {
            for j in 0..self.w2.shape()[1] {
                if rng.gen::<f32>() < mutation_rate {
                    let change = if rng.gen::<f32>() < mutation_strength {
                        rng.gen_range(-2..=2)
                    } else {
                        rng.gen_range(-1..=1)
                    };
                    self.w2[[i, j]] = (self.w2[[i, j]] + change).max(-5).min(5);
                }
            }
        }
        
        // バイアスの突然変異
        for i in 0..self.bias1.len() {
            if rng.gen::<f32>() < mutation_rate {
                let change = rng.gen_range(-1..=1);
                self.bias1[i] = (self.bias1[i] + change).max(-5).min(5);
            }
        }
        
        for i in 0..self.bias2.len() {
            if rng.gen::<f32>() < mutation_rate {
                let change = rng.gen_range(-1..=1);
                self.bias2[i] = (self.bias2[i] + change).max(-5).min(5);
            }
        }
    }
    
    fn crossover(&self, other: &Self) -> Self {
        let mut rng = rand::thread_rng();
        let mut child = self.clone();
        
        // 交叉操作
        for i in 0..self.w1.shape()[0] {
            for j in 0..self.w1.shape()[1] {
                if rng.gen::<f32>() < 0.5 {
                    child.w1[[i, j]] = other.w1[[i, j]];
                }
            }
        }
        
        for i in 0..self.w2.shape()[0] {
            for j in 0..self.w2.shape()[1] {
                if rng.gen::<f32>() < 0.5 {
                    child.w2[[i, j]] = other.w2[[i, j]];
                }
            }
        }
        
        child
    }
}

// HecatonTinyQNet（改良版）
struct HecatonTinyQNet {
    agents: Vec<BinaryQuaternionNet>,
    output_dim: usize,
    epsilon: f32,
    generation: usize,
}

impl HecatonTinyQNet {
    fn new(agent_num: usize, input_dim: usize, hidden_dim: usize, output_dim: usize) -> Self {
        let agents = (0..agent_num)
            .map(|_| BinaryQuaternionNet::new(input_dim, hidden_dim, output_dim))
            .collect();
        
        Self {
            agents,
            output_dim,
            epsilon: 0.5,
            generation: 0,
        }
    }
    
    fn predict(&self, input: &Array1<i8>) -> Array1<f32> {
        let votes: Vec<Array1<f32>> = self.agents.par_iter()
            .map(|agent| agent.predict(input))
            .collect();
        
        // 重み付き平均（上位エージェントを重視）
        let sum_votes = votes.iter().fold(Array1::zeros(self.output_dim), |acc, v| acc + v);
        sum_votes / self.agents.len() as f32
    }
    
    fn select_action(&self, input: &Array1<i8>, use_epsilon: bool) -> usize {
        let mut rng = rand::thread_rng();
        
        if use_epsilon && rng.gen::<f32>() < self.epsilon {
            rng.gen_range(0..self.output_dim)
        } else {
            let q_values = self.predict(input);
            
            // ソフトマックス選択（探索性を保つ）
            let max_q = q_values.fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let exp_values = q_values.mapv(|x| ((x - max_q) / 0.5).exp());
            let sum_exp = exp_values.sum();
            let probs = exp_values / sum_exp;
            
            // 確率的に選択
            let mut cumsum = 0.0;
            let r = rng.gen::<f32>();
            for (i, &p) in probs.iter().enumerate() {
                cumsum += p;
                if r < cumsum {
                    return i;
                }
            }
            
            self.output_dim - 1
        }
    }
    
    fn evolve(&mut self, env: &mut MazeEnvironment) {
        // 各エージェントを評価
        let mut fitness_scores: Vec<(usize, f32)> = self.agents.iter().enumerate()
            .map(|(idx, agent)| {
                let fitness = evaluate_agent(agent, env, 3);
                (idx, fitness)
            })
            .collect();
        
        // フィットネスでソート
        fitness_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        
        let best_fitness = fitness_scores[0].1;
        let avg_fitness = fitness_scores.iter().map(|(_, f)| f).sum::<f32>() / fitness_scores.len() as f32;
        
        if self.generation % 5 == 0 {
            println!("   世代 {}: 最高適応度 = {:.2}, 平均 = {:.2}", 
                     self.generation, best_fitness, avg_fitness);
        }
        
        // 新世代の生成
        let mut new_agents = Vec::new();
        
        // エリート保存（上位25%）
        let elite_count = self.agents.len() / 4;
        for i in 0..elite_count {
            new_agents.push(self.agents[fitness_scores[i].0].clone());
        }
        
        // 残りは交叉と突然変異で生成
        while new_agents.len() < self.agents.len() {
            // トーナメント選択
            let parent1_idx = tournament_selection(&fitness_scores, 3);
            let parent2_idx = tournament_selection(&fitness_scores, 3);
            
            let parent1 = &self.agents[parent1_idx];
            let parent2 = &self.agents[parent2_idx];
            
            // 交叉
            let mut child = parent1.crossover(parent2);
            
            // 突然変異（世代が進むにつれて率を下げる）
            let mutation_rate = 0.3 * (0.95_f32).powi(self.generation as i32);
            child.mutate(mutation_rate, 0.5);
            
            new_agents.push(child);
        }
        
        self.agents = new_agents;
        self.generation += 1;
        
        // イプシロンの減衰
        self.epsilon *= 0.98;
        self.epsilon = self.epsilon.max(0.05);
    }
}

// トーナメント選択
fn tournament_selection(fitness_scores: &[(usize, f32)], tournament_size: usize) -> usize {
    let mut rng = rand::thread_rng();
    let mut best_idx = 0;
    let mut best_fitness = f32::NEG_INFINITY;
    
    for _ in 0..tournament_size {
        let idx = rng.gen_range(0..fitness_scores.len());
        if fitness_scores[idx].1 > best_fitness {
            best_fitness = fitness_scores[idx].1;
            best_idx = fitness_scores[idx].0;
        }
    }
    
    best_idx
}

// エージェントの評価
fn evaluate_agent(agent: &BinaryQuaternionNet, env: &mut MazeEnvironment, episodes: usize) -> f32 {
    let mut total_reward = 0.0;
    let mut success_count = 0;
    
    for _ in 0..episodes {
        let mut state = env.reset();
        let mut episode_reward = 0.0;
        let max_steps = 30;
        
        for _ in 0..max_steps {
            let q_values = agent.predict(&state);
            let action = q_values.argmax().unwrap_or(0);
            
            let (next_state, reward, done) = env.step(action);
            episode_reward += reward;
            state = next_state;
            
            if done {
                success_count += 1;
                episode_reward += 5.0; // 追加ボーナス
                break;
            }
        }
        
        total_reward += episode_reward;
    }
    
    // 成功率も考慮
    total_reward + (success_count as f32 * 10.0)
}

// ArgMaxトレイト（手動実装）
trait ArgMax {
    fn argmax(&self) -> Option<usize>;
}

impl ArgMax for Array1<f32> {
    fn argmax(&self) -> Option<usize> {
        if self.is_empty() {
            return None;
        }
        
        let mut max_idx = 0;
        let mut max_val = self[0];
        
        for (idx, &val) in self.iter().enumerate().skip(1) {
            if val > max_val {
                max_val = val;
                max_idx = idx;
            }
        }
        
        Some(max_idx)
    }
}

fn main() {
    println!("HecatonTiny-QNet 迷路学習デモ（改良版）");
    println!("{}", "=".repeat(50));
    
    // 環境とモデルの初期化
    let maze_size = 5; // より小さい迷路から始める
    let mut env = MazeEnvironment::new(maze_size);
    let mut qnet = HecatonTinyQNet::new(32, 12, 24, 4); // より多くのエージェント
    
    println!("初期迷路:");
    env.render();
    
    // 学習前評価
    println!("\n学習前の性能:");
    test_performance(&qnet, &mut env, 10);
    
    // 進化学習
    println!("\n進化戦略による学習開始...");
    let generations = 50;
    
    for _ in 0..generations {
        qnet.evolve(&mut env);
    }
    
    // 学習後評価
    println!("\n学習後の性能:");
    let success_rate = test_performance(&qnet, &mut env, 20);
    
    // デモンストレーション
    if success_rate > 0.0 {
        println!("\n学習済みエージェントのデモ:");
        demonstrate_agent(&qnet, &mut env);
    }
    
    // 性能測定
    measure_performance(&qnet, &env);
    
    println!("\n実験完了!");
}

fn test_performance(qnet: &HecatonTinyQNet, env: &mut MazeEnvironment, episodes: usize) -> f32 {
    let mut success_count = 0;
    let mut total_steps = 0;
    let mut total_reward = 0.0;
    
    for _ in 0..episodes {
        let mut state = env.reset();
        let mut steps = 0;
        let mut episode_reward = 0.0;
        
        for _ in 0..50 {
            let action = qnet.select_action(&state, false);
            let (next_state, reward, done) = env.step(action);
            
            episode_reward += reward;
            state = next_state;
            steps += 1;
            
            if done {
                success_count += 1;
                break;
            }
        }
        
        total_steps += steps;
        total_reward += episode_reward;
    }
    
    let success_rate = success_count as f32 / episodes as f32 * 100.0;
    println!("   成功率: {}/{} ({:.1}%)", success_count, episodes, success_rate);
    println!("   平均ステップ数: {:.1}", total_steps as f32 / episodes as f32);
    println!("   平均報酬: {:.2}", total_reward / episodes as f32);
    
    success_rate
}

fn demonstrate_agent(qnet: &HecatonTinyQNet, env: &mut MazeEnvironment) {
    let mut state = env.reset();
    env.render();
    
    for step in 0..20 {
        let action = qnet.select_action(&state, false);
        let action_str = match action {
            0 => "↑", 1 => "↓", 2 => "←", 3 => "→", _ => "?"
        };
        
        let (next_state, _, done) = env.step(action);
        println!("\nアクション: {}", action_str);
        env.render();
        
        if done {
            println!("\nゴール到達！({} ステップ)", step + 1);
            break;
        }
        
        state = next_state;
    }
}

fn measure_performance(qnet: &HecatonTinyQNet, env: &MazeEnvironment) {
    println!("\n性能測定:");
    let state = env.get_state();
    let start = Instant::now();
    
    for _ in 0..1000 {
        let _ = qnet.predict(&state);
    }
    
    let elapsed = start.elapsed();
    println!("   平均推論時間: {:?}", elapsed / 1000);
    println!("   スループット: {:.0} 推論/秒", 1000.0 / elapsed.as_secs_f64());
    
    // メモリ使用量の詳細計算
    println!("\nメモリ使用量分析:");
    
    // 各エージェントのメモリ
    let w1_size = 12 * 24 * std::mem::size_of::<i8>();
    let w2_size = 24 * 4 * std::mem::size_of::<i8>();
    let bias1_size = 24 * std::mem::size_of::<i8>();
    let bias2_size = 4 * std::mem::size_of::<i8>();
    let agent_struct_size = std::mem::size_of::<BinaryQuaternionNet>();
    
    let memory_per_agent = w1_size + w2_size + bias1_size + bias2_size + agent_struct_size;
    let total_agent_memory = memory_per_agent * qnet.agents.len();
    
    println!("   エージェントあたり:");
    println!("     - W1 (12×24): {} bytes", w1_size);
    println!("     - W2 (24×4): {} bytes", w2_size);
    println!("     - Bias1, Bias2: {} bytes", bias1_size + bias2_size);
    println!("     - 構造体オーバーヘッド: {} bytes", agent_struct_size);
    println!("     - 合計: {} bytes", memory_per_agent);
    
    println!("\n   全エージェント ({} 体):", qnet.agents.len());
    println!("     - 合計メモリ: {} bytes ({:.2} KB)", 
             total_agent_memory, total_agent_memory as f32 / 1024.0);
    
    // HecatonTinyQNet自体のオーバーヘッド
    let qnet_overhead = std::mem::size_of::<HecatonTinyQNet>() + 
                       std::mem::size_of::<Vec<BinaryQuaternionNet>>();
    println!("     - 管理構造体: {} bytes", qnet_overhead);
    
    let total_memory = total_agent_memory + qnet_overhead;
    println!("\n   総メモリ使用量: {} bytes ({:.2} KB, {:.3} MB)", 
             total_memory, 
             total_memory as f32 / 1024.0,
             total_memory as f32 / 1024.0 / 1024.0);
    
    // プロセス全体のメモリ使用量を取得（Windows用）
    get_process_memory_info();
}

// Windows用のメモリ情報取得
#[cfg(target_os = "windows")]
fn get_process_memory_info() {
    use std::process::Command;
    
    let pid = std::process::id();
    println!("\n   プロセスメモリ情報 (PID: {}):", pid);
    
    // PowerShellコマンドでメモリ情報を取得
    match Command::new("powershell")
        .args(&[
            "-Command",
            &format!("Get-Process -Id {} | Select-Object -Property WorkingSet64, PrivateMemorySize64 | ConvertTo-Json", pid)
        ])
        .output() {
        Ok(output) => {
            if let Ok(result) = String::from_utf8(output.stdout) {
                // 簡易的なJSON解析
                if let Some(ws_start) = result.find("\"WorkingSet64\":") {
                    if let Some(ws_end) = result[ws_start..].find(",") {
                        let ws_str = &result[ws_start+15..ws_start+ws_end].trim();
                        if let Ok(ws_bytes) = ws_str.parse::<u64>() {
                            println!("     - ワーキングセット: {:.2} MB", ws_bytes as f64 / 1024.0 / 1024.0);
                        }
                    }
                }
                if let Some(pm_start) = result.find("\"PrivateMemorySize64\":") {
                    if let Some(pm_end) = result[pm_start..].find("}") {
                        let pm_str = &result[pm_start+22..pm_start+pm_end].trim();
                        if let Ok(pm_bytes) = pm_str.parse::<u64>() {
                            println!("     - プライベートメモリ: {:.2} MB", pm_bytes as f64 / 1024.0 / 1024.0);
                        }
                    }
                }
            }
        }
        Err(_) => {
            println!("     - (メモリ情報の取得に失敗)");
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn get_process_memory_info() {
    println!("     - (この環境ではプロセスメモリ情報は利用できません)");
}
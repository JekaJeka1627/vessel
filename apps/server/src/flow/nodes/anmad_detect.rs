use anyhow::{anyhow, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Mutex;

use super::{ExecutableNode, ExecutionResult};
use crate::flow::engine::ExecutionContext;

#[derive(Deserialize, Debug, Clone)]
struct AnmadDetectData {
    /// EWMA decay rate for mean tracking (0.0-1.0, higher = faster adaptation)
    alpha: f64,
    /// EWMA decay rate for variance tracking (0.0-1.0)
    beta: f64,
    /// Threshold multiplier: anomaly when deviation > k * sigma
    k: f64,
    /// Number of motif types to track
    num_motifs: usize,
    /// MQTT topic to publish anomaly alerts (optional)
    alert_topic: Option<String>,
}

struct AnmadState {
    mu: Vec<f64>,
    sigma_sq: Vec<f64>,
    time_step: u64,
}

pub struct AnmadDetectNode {
    data: AnmadDetectData,
    state: Mutex<AnmadState>,
}

impl AnmadDetectNode {
    pub fn new(node_data: &Value) -> Result<Self> {
        let data: AnmadDetectData = serde_json::from_value(node_data.clone())?;
        if data.num_motifs == 0 {
            return Err(anyhow!("num_motifs must be > 0"));
        }
        if data.alpha <= 0.0 || data.alpha > 1.0 {
            return Err(anyhow!("alpha must be in (0, 1]"));
        }
        if data.beta <= 0.0 || data.beta > 1.0 {
            return Err(anyhow!("beta must be in (0, 1]"));
        }
        if data.k <= 0.0 {
            return Err(anyhow!("k must be > 0"));
        }
        let state = AnmadState {
            mu: vec![0.0; data.num_motifs],
            sigma_sq: vec![0.01; data.num_motifs],
            time_step: 0,
        };
        Ok(Self {
            data,
            state: Mutex::new(state),
        })
    }
}

#[async_trait]
impl ExecutableNode for AnmadDetectNode {
    async fn execute(
        &self,
        _context: &mut ExecutionContext,
        inputs: HashMap<String, Value>,
    ) -> Result<ExecutionResult> {
        // Input: "motif_freqs" — a JSON array of f64 values representing
        // the current motif frequency vector from the sensor network.
        let freqs_value = inputs
            .get("motif_freqs")
            .ok_or_else(|| anyhow!("'motif_freqs' input missing"))?;

        let freqs: Vec<f64> = match freqs_value.as_array() {
            Some(arr) => arr
                .iter()
                .map(|v| v.as_f64().unwrap_or(0.0))
                .collect(),
            None => return Err(anyhow!("'motif_freqs' must be a JSON array of numbers")),
        };

        if freqs.len() != self.data.num_motifs {
            return Err(anyhow!(
                "Expected {} motif frequencies, got {}",
                self.data.num_motifs,
                freqs.len()
            ));
        }

        let mut state = self.state.lock().map_err(|e| anyhow!("Lock error: {}", e))?;
        state.time_step += 1;

        let alpha = self.data.alpha;
        let beta = self.data.beta;
        let k = self.data.k;
        let num_motifs = self.data.num_motifs;

        let mut deviations = vec![0.0; num_motifs];
        let mut anomalous_motifs = Vec::new();
        let mut upper_bounds = vec![0.0; num_motifs];
        let mut lower_bounds = vec![0.0; num_motifs];

        for i in 0..num_motifs {
            // Update EWMA mean
            state.mu[i] = alpha * freqs[i] + (1.0 - alpha) * state.mu[i];

            // Update EWMA variance
            let diff = freqs[i] - state.mu[i];
            state.sigma_sq[i] = beta * diff * diff + (1.0 - beta) * state.sigma_sq[i];

            let sigma = state.sigma_sq[i].max(1e-10).sqrt();
            upper_bounds[i] = state.mu[i] + k * sigma;
            lower_bounds[i] = state.mu[i] - k * sigma;

            // Check for anomaly
            if freqs[i] > upper_bounds[i] || freqs[i] < lower_bounds[i] {
                deviations[i] = (freqs[i] - state.mu[i]).abs();
                anomalous_motifs.push(json!({
                    "motif_index": i,
                    "observed": freqs[i],
                    "expected": state.mu[i],
                    "deviation": deviations[i],
                    "upper_bound": upper_bounds[i],
                    "lower_bound": lower_bounds[i],
                }));
            }
        }

        // Composite anomaly score (equal-weighted)
        let w = 1.0 / num_motifs as f64;
        let score: f64 = deviations.iter().map(|d| w * d).sum();
        let is_anomaly = !anomalous_motifs.is_empty();

        let result = json!({
            "time_step": state.time_step,
            "anomaly_score": score,
            "is_anomaly": is_anomaly,
            "anomalous_motifs": anomalous_motifs,
            "mu": state.mu,
            "upper_bounds": upper_bounds,
            "lower_bounds": lower_bounds,
        });

        let mut outputs_map = HashMap::new();
        outputs_map.insert("result".to_string(), result.clone());
        outputs_map.insert("anomaly_score".to_string(), json!(score));
        outputs_map.insert("is_anomaly".to_string(), json!(is_anomaly));

        Ok(ExecutionResult {
            outputs: outputs_map,
            ..Default::default()
        })
    }
}

pub mod config;
pub mod filters;
pub mod parse;

pub use config::Config;
pub use filters::{get_filter, MetricFilter};
pub use parse::ParsedSample;

use tachometer_writer::Row;

/// Scrape a Prometheus endpoint and return rows
pub async fn scrape_endpoint(
    url: &str,
    endpoint_name: &str,
    filter: Option<&dyn MetricFilter>,
) -> Result<Vec<Row>, anyhow::Error> {
    // Handle file:// URLs specially
    let text = if url.starts_with("file://") {
        let path = url.strip_prefix("file://").unwrap();
        std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("Failed to read file {}: {}", path, e))?
    } else {
        // One client for every scrape: reqwest::get builds a new client (TLS context, DNS
        // resolver, connection pool) per call, which at ~70 scrapes/s costs many cores and
        // churns the allocator.
        static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
        let response = CLIENT
            .get_or_init(reqwest::Client::new)
            .get(url)
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("Failed to fetch URL {}: {}", url, e))?;
        response
            .text()
            .await
            .map_err(|e| anyhow::anyhow!("Failed to read response text: {}", e))?
    };

    // Parse Prometheus text format using our custom parser that preserves _count and _sum
    let samples = parse::parse_prometheus_samples(&text)?;

    // Apply filters and convert to rows
    let rows = if let Some(f) = filter {
        parse::samples_to_rows_with_filter(samples, endpoint_name, f)
    } else {
        parse::samples_to_rows(samples, endpoint_name)
    };

    Ok(rows)
}

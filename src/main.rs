use axum::{
    Router,
    Json,
    http::StatusCode,
    routing::{get, post},
};

use serde::{Serialize, Deserialize};
use serde_json::json;
use tokio::net::TcpListener;
use reqwest::Client;
use std::env;

#[derive(Deserialize)]
struct Document {
    title: String,
    content: String,
}

#[derive(Serialize)]
struct DocumentResponse {
    message: String,
    title: String,
    total_chunks: usize,
    chunks: Vec<String>,
    embeddings: Vec<EmbeddingData>,
}

#[derive(Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingData>,
}

#[derive(Serialize, Deserialize)]
struct EmbeddingData {
    index: usize,
    embedding: Vec<f32>,
}

async fn home() -> &'static str {
    "Server is running"
}

fn chunk_text(text: &str, chunk_size: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();

    let mut chunks: Vec<String> = Vec::new();

    for chunk in words.chunks(chunk_size) {
        chunks.push(chunk.join(" "));
    }

    chunks
}

async fn generate_embeddings(
    chunks: &[String],
    api_key: &str,
) -> Result<EmbeddingResponse, reqwest::Error> {
    let client = Client::new();

    let response = client
        .post("https://openrouter.ai/api/v1/embeddings")
        .bearer_auth(api_key)
        .json(&json!({
            "model": "openai/text-embedding-3-small",
            "input": chunks
        }))
        .send()
        .await?
        .error_for_status()?
        .json::<EmbeddingResponse>()
        .await?;

    Ok(response)
}

async fn add_document(
    Json(document): Json<Document>,
) -> Result<Json<DocumentResponse>, (StatusCode, String)> {

    let chunks = chunk_text(&document.content, 5);

    if chunks.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            String::from("Document cannot be empty"),
        ));
    }

    let api_key = match env::var("OPENROUTER_API_KEY") {
        Ok(key) => key,
        Err(_) => {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                String::from("API key is missing"),
            ));
        }
    };

    let response = match generate_embeddings(&chunks, &api_key).await {
        Ok(response) => response,
        Err(error) => {
            eprintln!("{}", error);

            return Err((
                StatusCode::BAD_GATEWAY,
                String::from("Failed to generate embeddings"),
            ));
        }
    };

    Ok(Json(DocumentResponse {
        message: String::from("Embeddings generated successfully"),
        title: document.title,
        total_chunks: chunks.len(),
        chunks,
        embeddings: response.data,
    }))
}

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();

    let app = Router::new()
        .route("/", get(home))
        .route("/document", post(add_document));

    let listener = TcpListener::bind("127.0.0.1:3000")
        .await
        .unwrap();

    println!("Server running at http://127.0.0.1:3000");

    axum::serve(listener, app).await.unwrap();
}
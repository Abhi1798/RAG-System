#!/bin/bash
# deploy.sh — Build, push to ECR, and deploy to ECS Fargate
# Usage: ./scripts/deploy.sh [staging|production]
set -euo pipefail

ENV=${1:-staging}
REGION=${AWS_REGION:-us-east-1}
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
ECR_REPO="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com/rag-system"
ECS_CLUSTER="rag-${ENV}"
ECS_SERVICE="rag-api"
IMAGE_TAG=$(git rev-parse --short HEAD)

echo "🚀 Deploying RAG System to ${ENV}"
echo "   Region:  ${REGION}"
echo "   Account: ${ACCOUNT_ID}"
echo "   Tag:     ${IMAGE_TAG}"

# 1. Login to ECR
aws ecr get-login-password --region "$REGION" | \
  docker login --username AWS --password-stdin "$ECR_REPO"

# 2. Build image
echo "📦 Building Docker image..."
docker build \
  --platform linux/amd64 \
  -t "rag-system:${IMAGE_TAG}" \
  -t "rag-system:latest" \
  .

# 3. Tag and push
docker tag "rag-system:${IMAGE_TAG}" "${ECR_REPO}:${IMAGE_TAG}"
docker tag "rag-system:latest" "${ECR_REPO}:latest"

echo "⬆️  Pushing to ECR..."
docker push "${ECR_REPO}:${IMAGE_TAG}"
docker push "${ECR_REPO}:latest"

# 4. Update ECS service
echo "🔄 Updating ECS service..."
aws ecs update-service \
  --cluster "$ECS_CLUSTER" \
  --service "$ECS_SERVICE" \
  --force-new-deployment \
  --region "$REGION"

# 5. Wait for stability
echo "⏳ Waiting for deployment to stabilize..."
aws ecs wait services-stable \
  --cluster "$ECS_CLUSTER" \
  --services "$ECS_SERVICE" \
  --region "$REGION"

echo "✅ Deployment complete!"
echo "   Image: ${ECR_REPO}:${IMAGE_TAG}"

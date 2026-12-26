#!/bin/bash

# Frontend Startup Script
echo "Starting Modelwright frontend..."

# Navigate to frontend directory
cd frontend || {
    echo "Frontend directory not found!"
    exit 1
}

# Check if Node.js is installed
if ! command -v node &> /dev/null; then
    echo "Node.js is not installed. Please install Node.js 18+"
    exit 1
fi

# Check Node version
NODE_VERSION=$(node -v | cut -d'v' -f2 | cut -d'.' -f1)
NODE_VERSION=$(node -v | cut -d'v' -f2 | cut -d'.' -f1)

if [ "$NODE_VERSION" -lt 24 ]; then
    echo "Node.js version v24.14.1 is required. Current version: $(node -v)"
    exit 1
fi

# Check if node_modules exists
if [ ! -d "node_modules" ]; then
    echo "Installing dependencies..."
    npm install
fi

# MW_PORT is the port the backend was started on (scripts/start_backend.sh). When it is set, it decides the API address
# for this run; Vite prefers an exported variable over frontend/.env. An exported VITE_API_URL wins over both.
if [ -n "$MW_PORT" ] && [ -z "$VITE_API_URL" ]; then
    export VITE_API_URL="http://localhost:$MW_PORT/api/v1"
fi
BACKEND_PORT="${MW_PORT:-8000}"

# Create .env file if it doesn't exist
if [ ! -f ".env" ]; then
    echo "Creating .env file..."

    cat > .env << EOL
VITE_API_URL=http://localhost:$BACKEND_PORT/api/v1
EOL
fi

# Check if backend is running
echo "Checking if backend is running on port $BACKEND_PORT..."

if ! curl -s "http://localhost:$BACKEND_PORT/docs" > /dev/null; then
    echo "Warning: Backend is not running on port $BACKEND_PORT"
    echo "Please start the backend first:"
    echo "MW_PORT=$BACKEND_PORT scripts/start_backend.sh"
    echo ""

    read -p "Continue anyway? (y/n) " -n 1 -r
    echo

    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Start frontend
echo "Starting frontend development server..."
echo "Frontend will be available at: http://localhost:3000"
echo "Press Ctrl+C to stop"
echo ""

npm run dev

$ErrorActionPreference = "Stop"

$container = "agentforge-postgres"
$database = "agentforge_test"

Write-Host "Checking PostgreSQL container..." -ForegroundColor Cyan

$existsOutput = docker exec $container psql -U agentforge -d postgres -tAc "SELECT EXISTS (SELECT 1 FROM pg_database WHERE datname = '$database');"

if ($LASTEXITCODE -ne 0) {
    throw "Cannot connect to PostgreSQL."
}

$exists = (@($existsOutput) -join "").Trim()

if ($exists -eq "f") {

    Write-Host "Creating test database..." -ForegroundColor Yellow

    $createOutput = docker exec $container psql -U agentforge -d postgres -v ON_ERROR_STOP=1 -c "CREATE DATABASE $database;"

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create test database."
    }

    Write-Host "Created database: $database" -ForegroundColor Green

}
elseif ($exists -eq "t") {

    Write-Host "Database already exists: $database" -ForegroundColor Green

}
else {

    throw "Unexpected database query result: $exists"

}

Write-Host "Initialization completed." -ForegroundColor Green
Write-Host "Development database agentforge was not modified." -ForegroundColor Green

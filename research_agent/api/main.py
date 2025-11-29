"""FastAPI application for the Deep Research Agent."""

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from typing import Optional, AsyncGenerator, Dict
from datetime import datetime
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

from research_agent.agent.research_agent import DeepResearchAgent
from research_agent.agent.callbacks import ResearchStreamingCallback
from research_agent.utils.config import get_config
from research_agent.utils.logger import get_logger


logger = get_logger(__name__)


# Job storage for polling
class JobStatus:
    """Status of a research job."""
    def __init__(self, job_id: str, query: str, user_id: Optional[str] = None):
        self.job_id = job_id
        self.query = query
        self.user_id = user_id
        self.status = "pending"  # pending, running, completed, failed
        self.progress = 0.0
        self.result = None
        self.error = None
        self.created_at = datetime.utcnow()
        self.updated_at = datetime.utcnow()
        self.events = []
    
    def to_dict(self):
        """Convert to dictionary for JSON response."""
        return {
            "job_id": self.job_id,
            "query": self.query,
            "user_id": self.user_id,
            "status": self.status,
            "progress": self.progress,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "events_count": len(self.events)
        }


# Global job storage
_jobs: Dict[str, JobStatus] = {}


# Request/Response Models
class ResearchRequest(BaseModel):
    """Request model for research endpoint."""
    query: str = Field(min_length=1, max_length=500, description="Research query")
    user_id: Optional[str] = Field(default=None, description="User identifier for memory isolation")


class JobResponse(BaseModel):
    """Response model for job creation."""
    job_id: str
    status: str
    message: str


class JobStatusResponse(BaseModel):
    """Response model for job status."""
    job_id: str
    query: str
    user_id: Optional[str]
    status: str
    progress: float
    result: Optional[dict]
    error: Optional[str]
    created_at: str
    updated_at: str
    events_count: int


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    version: str
    config: dict


# Global agent instance
_agent: Optional[DeepResearchAgent] = None


def get_agent() -> DeepResearchAgent:
    """Get or create the global agent instance."""
    global _agent
    if _agent is None:
        config = get_config()
        
        # Initialize LLM based on configuration
        if config.llm_provider == "openai":
            llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0.7,
                api_key=config.openai_api_key
            )
            logger.info("Initialized OpenAI LLM")
        else:
            llm = ChatAnthropic(
                model="claude-3-5-sonnet-20241022",
                temperature=0.7,
                api_key=config.anthropic_api_key
            )
            logger.info("Initialized Anthropic LLM")
        
        # Create agent
        _agent = DeepResearchAgent(
            llm=llm,
            search_provider=config.search_provider
        )
        logger.info("Deep Research Agent initialized")
    
    return _agent


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown."""
    # Startup
    logger.info("Starting Deep Research Agent API")
    try:
        config = get_config()
        logger.info(f"Configuration loaded: provider={config.search_provider}, max_tool_calls={config.max_tool_calls}")
        
        # Initialize agent
        get_agent()
        logger.info("Agent initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize application: {e}", exc_info=True)
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down Deep Research Agent API")


# Create FastAPI app
app = FastAPI(
    title="Deep Research Agent API",
    description="Autonomous AI-powered research agent with multi-step planning and execution",
    version="1.0.0",
    lifespan=lifespan
)


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Error handling middleware
@app.middleware("http")
async def error_handling_middleware(request: Request, call_next):
    """Global error handling middleware."""
    try:
        response = await call_next(request)
        return response
    except Exception as e:
        logger.error(
            f"Unhandled error in {request.method} {request.url.path}: {str(e)}",
            exc_info=True,
            extra={"context": {
                "method": request.method,
                "path": request.url.path,
                "error": str(e)
            }}
        )
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


# Logging middleware
@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    """Log all API requests."""
    logger.info(
        f"Request: {request.method} {request.url.path}",
        extra={"context": {
            "method": request.method,
            "path": request.url.path,
            "client": request.client.host if request.client else "unknown"
        }}
    )
    
    response = await call_next(request)
    
    logger.info(
        f"Response: {request.method} {request.url.path} - {response.status_code}",
        extra={"context": {
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code
        }}
    )
    
    return response


@app.get("/", response_model=dict)
async def root():
    """Root endpoint."""
    return {
        "name": "Deep Research Agent API",
        "version": "1.0.0",
        "description": "Claim verification and deep research with multiple connection methods",
        "endpoints": {
            "health": "GET /health - Health check",
            "research_async": "POST /research - Start async research job (polling)",
            "research_status": "GET /research/{job_id} - Check job status (polling)",
            "research_ws": "WS /ws/research - WebSocket research (real-time)",
            "research_stream": "POST /research/stream - SSE streaming (legacy)"
        },
        "recommended": "Use /research (polling) or /ws/research (WebSocket) for long-running tasks"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns application status and configuration.
    """
    try:
        config = get_config()
        
        return HealthResponse(
            status="healthy",
            version="1.0.0",
            config={
                "search_provider": config.search_provider,
                "max_tool_calls": config.max_tool_calls,
                "max_research_tasks": config.max_research_tasks,
                "log_level": config.log_level
            }
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}", exc_info=True)
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {str(e)}")


@app.post("/research", response_model=JobResponse)
async def create_research_job(request: ResearchRequest):
    """
    Create an async research job (polling-based).
    
    This endpoint immediately returns a job_id that can be used to poll
    for results. Ideal for long-running research tasks (>1 minute).
    
    Args:
        request: ResearchRequest with query and optional user_id
        
    Returns:
        JobResponse with job_id and status
        
    Example:
        POST /research
        {"query": "Verify: vaccines cause autism", "user_id": "user123"}
        
        Response:
        {"job_id": "abc-123", "status": "pending", "message": "Job created"}
        
        Then poll: GET /research/abc-123
    """
    job_id = str(uuid.uuid4())
    job = JobStatus(job_id, request.query, request.user_id)
    _jobs[job_id] = job
    
    logger.info(
        f"Created research job",
        extra={"context": {
            "job_id": job_id,
            "query": request.query,
            "user_id": request.user_id
        }}
    )
    
    # Start research in background
    asyncio.create_task(_execute_research_job(job_id))
    
    return JobResponse(
        job_id=job_id,
        status="pending",
        message="Research job created. Poll /research/{job_id} for status."
    )


@app.get("/research/{job_id}", response_model=JobStatusResponse)
async def get_research_status(job_id: str):
    """
    Get status of a research job (polling endpoint).
    
    Poll this endpoint to check the status of your research job.
    
    Args:
        job_id: Job ID returned from POST /research
        
    Returns:
        JobStatusResponse with current status and results
        
    Status values:
        - pending: Job is queued
        - running: Research is in progress
        - completed: Research finished successfully
        - failed: Research failed with error
        
    Example:
        GET /research/abc-123
        
        Response (running):
        {"job_id": "abc-123", "status": "running", "progress": 0.5, ...}
        
        Response (completed):
        {"job_id": "abc-123", "status": "completed", "result": {...}, ...}
    """
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    job = _jobs[job_id]
    return JobStatusResponse(**job.to_dict())


async def _execute_research_job(job_id: str):
    """Execute research job in background."""
    job = _jobs[job_id]
    
    try:
        job.status = "running"
        job.updated_at = datetime.utcnow()
        
        logger.info(f"Starting research job {job_id}")
        
        # Get agent
        agent = get_agent()
        
        # Execute research
        result = await agent.research(
            query=job.query,
            user_id=job.user_id
        )
        
        # Store result
        job.status = "completed"
        job.progress = 1.0
        job.result = {
            "query": result.query,
            "text": result.text,
            "sources": [
                {
                    "title": s.title,
                    "url": s.url,
                    "content": s.content[:500],
                    "published_date": s.published_date,
                    "credibility": s.credibility.value if s.credibility else None,
                    "evidence_type": s.evidence_type.value if s.evidence_type else None
                }
                for s in result.sources
            ],
            "verification_summary": result.verification_summary,
            "charts_count": len(result.charts),
            "sources_count": len(result.sources),
            "execution_time": result.execution_time
        }
        job.updated_at = datetime.utcnow()
        
        logger.info(
            f"Research job {job_id} completed",
            extra={"context": {
                "job_id": job_id,
                "sources_count": len(result.sources),
                "execution_time": result.execution_time
            }}
        )
        
    except Exception as e:
        job.status = "failed"
        job.error = str(e)
        job.updated_at = datetime.utcnow()
        
        logger.error(
            f"Research job {job_id} failed: {str(e)}",
            exc_info=True,
            extra={"context": {
                "job_id": job_id,
                "error": str(e)
            }}
        )


@app.post("/research/stream")
async def research_stream(request: ResearchRequest):
    """
    Stream research progress via Server-Sent Events (SSE).
    
    Executes autonomous research on the provided query and streams
    real-time progress updates including:
    - Research plan creation
    - Tool execution (web search, code execution, memory search)
    - Agent actions and decisions
    - Final research results
    
    Args:
        request: ResearchRequest with query and optional user_id
        
    Returns:
        StreamingResponse with Server-Sent Events
    """
    logger.info(
        f"Starting research stream",
        extra={"context": {
            "query": request.query,
            "user_id": request.user_id
        }}
    )
    
    async def event_generator() -> AsyncGenerator[str, None]:
        """Generate Server-Sent Events for research progress."""
        event_queue: asyncio.Queue = asyncio.Queue()
        
        try:
            # Create streaming callback
            callback = ResearchStreamingCallback(event_queue)
            
            # Get agent with streaming callback
            agent = get_agent()
            agent.stream_handler = callback
            
            # Send initial event
            yield f"data: {json.dumps({'type': 'start', 'query': request.query})}\n\n"
            
            # Start research in background task
            research_task = asyncio.create_task(
                agent.research(
                    query=request.query,
                    user_id=request.user_id
                )
            )
            
            # Stream events from queue
            while not research_task.done():
                try:
                    # Wait for event with timeout
                    event = await asyncio.wait_for(
                        event_queue.get(),
                        timeout=0.5
                    )
                    
                    # Send event to client
                    yield f"data: {json.dumps(event)}\n\n"
                    
                except asyncio.TimeoutError:
                    # Send keepalive
                    yield f": keepalive\n\n"
                    continue
            
            # Get final result
            try:
                result = await research_task
                
                # Send final result event
                final_event = {
                    "type": "complete",
                    "result": {
                        "query": result.query,
                        "text": result.text,
                        "sources": [
                            {
                                "title": s.title,
                                "url": s.url,
                                "content": s.content[:500],  # Truncate for streaming
                                "published_date": s.published_date
                            }
                            for s in result.sources
                        ],
                        "charts_count": len(result.charts),
                        "sources_count": len(result.sources),
                        "execution_time": result.execution_time
                    }
                }
                
                yield f"data: {json.dumps(final_event)}\n\n"
                
                logger.info(
                    f"Research completed successfully",
                    extra={"context": {
                        "query": request.query,
                        "sources_count": len(result.sources),
                        "execution_time": result.execution_time
                    }}
                )
                
            except Exception as e:
                logger.error(
                    f"Research task failed: {str(e)}",
                    exc_info=True,
                    extra={"context": {
                        "query": request.query,
                        "error": str(e)
                    }}
                )
                
                # Send error event
                error_event = {
                    "type": "error",
                    "error": str(e),
                    "error_type": type(e).__name__
                }
                yield f"data: {json.dumps(error_event)}\n\n"
            
        except Exception as e:
            logger.error(
                f"Stream generation failed: {str(e)}",
                exc_info=True,
                extra={"context": {
                    "query": request.query,
                    "error": str(e)
                }}
            )
            
            # Send error event
            error_event = {
                "type": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }
            yield f"data: {json.dumps(error_event)}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"  # Disable nginx buffering
        }
    )


@app.websocket("/ws/research")
async def websocket_research(websocket: WebSocket):
    """
    WebSocket endpoint for real-time research updates.
    
    Provides real-time bidirectional communication for research tasks.
    Ideal for interactive applications that need immediate feedback.
    
    Protocol:
        Client sends: {"query": "...", "user_id": "..."}
        Server sends: {"type": "event_type", "data": {...}}
        
    Event types:
        - start: Research started
        - plan: Research plan created
        - tool_call: Tool execution
        - progress: Progress update
        - result: Final result
        - error: Error occurred
        
    Example:
        const ws = new WebSocket('ws://localhost:8000/ws/research');
        ws.send(JSON.stringify({query: "Verify: coffee is bad", user_id: "user123"}));
        ws.onmessage = (event) => console.log(JSON.parse(event.data));
    """
    await websocket.accept()
    
    try:
        # Receive research request
        data = await websocket.receive_json()
        query = data.get("query")
        user_id = data.get("user_id")
        
        if not query:
            await websocket.send_json({
                "type": "error",
                "error": "Query is required"
            })
            await websocket.close()
            return
        
        logger.info(
            f"WebSocket research started",
            extra={"context": {
                "query": query,
                "user_id": user_id
            }}
        )
        
        # Send start event
        await websocket.send_json({
            "type": "start",
            "query": query,
            "timestamp": datetime.utcnow().isoformat()
        })
        
        # Create event queue for callbacks
        event_queue: asyncio.Queue = asyncio.Queue()
        callback = ResearchStreamingCallback(event_queue)
        
        # Get agent with callback
        agent = get_agent()
        agent.stream_handler = callback
        
        # Start research task
        research_task = asyncio.create_task(
            agent.research(query=query, user_id=user_id)
        )
        
        # Stream events to WebSocket
        while not research_task.done():
            try:
                # Get event from queue with timeout
                event = await asyncio.wait_for(
                    event_queue.get(),
                    timeout=1.0
                )
                
                # Send event to client
                await websocket.send_json(event)
                
            except asyncio.TimeoutError:
                # Send keepalive ping
                await websocket.send_json({
                    "type": "ping",
                    "timestamp": datetime.utcnow().isoformat()
                })
                continue
        
        # Get final result
        try:
            result = await research_task
            
            # Send final result
            await websocket.send_json({
                "type": "result",
                "data": {
                    "query": result.query,
                    "text": result.text,
                    "sources": [
                        {
                            "title": s.title,
                            "url": s.url,
                            "content": s.content[:500],
                            "published_date": s.published_date,
                            "credibility": s.credibility.value if s.credibility else None,
                            "evidence_type": s.evidence_type.value if s.evidence_type else None
                        }
                        for s in result.sources
                    ],
                    "verification_summary": result.verification_summary,
                    "charts_count": len(result.charts),
                    "sources_count": len(result.sources),
                    "execution_time": result.execution_time
                },
                "timestamp": datetime.utcnow().isoformat()
            })
            
            logger.info(
                f"WebSocket research completed",
                extra={"context": {
                    "query": query,
                    "sources_count": len(result.sources),
                    "execution_time": result.execution_time
                }}
            )
            
        except Exception as e:
            logger.error(
                f"WebSocket research failed: {str(e)}",
                exc_info=True
            )
            
            await websocket.send_json({
                "type": "error",
                "error": str(e),
                "error_type": type(e).__name__,
                "timestamp": datetime.utcnow().isoformat()
            })
        
        # Close connection
        await websocket.close()
        
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(
            f"WebSocket error: {str(e)}",
            exc_info=True
        )
        try:
            await websocket.send_json({
                "type": "error",
                "error": str(e),
                "error_type": type(e).__name__
            })
            await websocket.close()
        except:
            pass


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "research_agent.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

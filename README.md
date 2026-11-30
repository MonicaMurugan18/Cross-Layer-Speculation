# Cross-Layer Speculation
### Joint Token- and Action-Level Budget Scheduling for LLM Agent Serving

## Overview

Cross-Layer Speculation is a research-oriented project that explores an optimization approach for improving the efficiency of Large Language Model (LLM) agent serving.

Traditional LLM agents generate responses and execute tools sequentially. This can introduce additional latency, especially when an agent requires multiple tool calls to complete a task.

This project investigates **joint token-level and action-level budget scheduling**, allowing an agent to manage speculative token generation and tool execution together.

The goal is to reduce agent response latency while maintaining reliable execution.

## Problem Statement

LLM-based agents often experience high response latency due to:

- Sequential tool execution.
- Delays between reasoning and action execution.
- Inefficient allocation of token and tool-execution budgets.
- Unnecessary speculative work when predictions are incorrect.

The project addresses these challenges by exploring a cross-layer scheduling mechanism that coordinates token speculation and action-level execution.

## Proposed Approach

The project introduces a joint budget scheduling approach for LLM agent serving.

The system explores:

- Token-level speculation to simulate predictive token generation.
- Action-level scheduling to manage tool execution.
- Joint budget allocation across tokens and actions.
- Speculative execution and rollback considerations.
- Latency measurement and performance comparison.

## System Architecture

The system consists of the following components:

1. **React + Vite Frontend**  
   Provides the user interface for interacting with the agent.

2. **FastAPI Backend**  
   Handles user requests and communicates with the agent runtime.

3. **Agent Runtime**  
   Coordinates agent reasoning, speculative execution, and tool calls.

4. **C4 Joint Budget Scheduler**  
   Implements the proposed joint token- and action-level scheduling approach.

5. **Mock Tool Server**  
   Provides deterministic tools with configurable execution delays for controlled experiments.

## Experimental Setup

The initial prototype uses a controlled mock tool environment rather than real external APIs.

The mock tool server includes:

- 15 deterministic tools.
- Fast tools with approximately 1–5 ms latency.
- Medium tools with approximately 40–80 ms latency.
- Slow tools with approximately 300–800 ms latency.

Tool execution is logged using request identifiers, timestamps, tool names, and latency measurements.

The experimental setup enables comparison between different scheduling configurations under consistent conditions.

## Technologies Used

- Python
- FastAPI
- React
- Vite
- LLM Agent Runtime
- Tool Execution Simulation
- Git and GitHub

## Research Objective

The primary objective is to investigate whether coordinating token-level speculation and action-level scheduling can improve the latency and efficiency of LLM agent serving.

The project focuses on evaluating the trade-offs between speculative execution, tool latency, budget allocation, and execution reliability.


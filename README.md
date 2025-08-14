# CertaintiAI - Project R&D Evaluation System

A comprehensive AI-powered system for evaluating Research and Development (R&D) potential in projects. This system processes various project artifacts, generates summaries, performs assessments, and calculates R&D credits using advanced AI techniques.

## Overview

The system provides several key services:
- Project Information Ingestion (documents, surveys, timesheets, interactions)
- Automated Project Summary Generation
- Assessment Question & Answering
- R&D Credits Calculation
- AI-powered Interaction Generation
- Intelligent Document Tagging

## System Architecture

The application is built using Python and served via FastAPI. Key components include:
- FastAPI Web Server
- Vector Database for Document Storage
- SQL Database for Metadata and Results
- LLM Integration for AI Processing
- Redis for Task Queue Management

## Prerequisites

- Python 3.12
- Docker and Docker Compose
- SQL Database (MySQL)
- Redis Server
- Chroma Vector Database
- Required Python packages (see `requirements.txt`)
- Necessary API keys and credentials
- Empty `logs` directory in project root
- Running Chroma Vector Database instance

## Environment Setup

1. Clone the repository
2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```
3. Install dependencies:
```bash
pip install -r requirements.txt
```
4. Create logs directory in the project root (required):
```bash
mkdir logs
```
5. Start the Chroma Vector Database (required, ensure virtual environment is activated):
```bash
chroma run
```
Note: The Chroma Vector Database must be running before starting the API server.

6. Configure environment variables in `.env` file:

## Running the Application

### Local Development
To start the API server:
```bash
python app.py
```
This will start the FastAPI server on port 5004.

### Using Docker
```bash
docker build -t RAG .
docker run -p 5004:5004 RAG
```

## API Endpoints

### Main Endpoint
- `POST /generate_project_summary`: Primary endpoint that triggers the complete AI flow for a project or company

### Other Endpoints
- `POST /rag_ingest`: Ingests project documents and data
- `POST /summarize`: Generates project summaries
- `POST /assessment`: Performs project assessment
- `POST /rnd_calculate`: Calculates R&D potential
- `POST /initialize_vector_db`: Initializes vector database
- `POST /update_old_data`: Updates existing project data
- `POST /retag_info`: Retags project information

## Project Structure

```
├── app.py                 # Main application file
├── src/
│   ├── assessment/       # Assessment logic
│   ├── clustering/       # Document clustering
│   ├── llm/             # LLM integration
│   ├── processor/       # Document processing
│   ├── rnd_model/       # R&D calculation models
│   ├── tagging/         # Document tagging
│   └── utils/           # Utility functions
├── Dockerfile           # Docker configuration
└── requirements.txt     # Python dependencies
```

## Key Features

1. **Document Processing**
   - Supports multiple document types (PDF, DOCX, TXT)
   - Intelligent text extraction and processing
   - Document metadata management

2. **AI-Powered Analysis**
   - Project summary generation
   - R&D potential assessment
   - Interaction generation
   - Document tagging and classification

3. **Data Management**
   - Vector database for efficient document storage
   - SQL database for structured data
   - Redis for task queue management

## Development Guidelines

1. **Code Organization**
   - Follow the existing module structure
   - Keep related functionality together
   - Use appropriate naming conventions

2. **Error Handling**
   - Implement proper error logging
   - Use try-except blocks for error management
   - Maintain detailed logs for debugging

3. **Testing**
   - Write unit tests for new features
   - Test API endpoints thoroughly
   - Validate data processing pipelines

## Deployment

The application can be deployed using Docker:

1. Build the Docker image:
```bash
docker build -t RAG .
```

2. Run the container:
```bash
docker run -p 5004:5004 certainti-ai
```

## Key Tables Maintained by AI Service in database

The AI system maintains several key tables in the SQL database to manage project summaries, assessments, qre score, and interactions. 

## Below is a summary of these tables:

1. **master_project_ai_summary**
   - **Description:** This table contains a record for each project summary. The summary is stored as an HTML snippet for better rendering in the frontend.

2. **master_project_ai_summary_sections**
   - **Description:** This table contains records for individual summary sections.

3. **master_project_ai_summary_source**
   - **Description:** This table indicates the source of information used to generate a particular summary section, ensuring traceability and transparency.

4. **master_project_ai_assessment**
   - **Description:** This table is populated after the assessment question and answering process, as well as when the QRE score is generated during the evaluation.

5. **master_project_assessment_details**
   - **Description:** This table contains records for each assessment question and answer, along with the information referred when answering the question and the rationale behind each answer.

6. **master_project_ai_interaction**
   - **Description:** This table contains the records that ai has generated to send to project managers for getting more information about project to fill our infomration gap about the project.  Each set of interactions is mapped to each assessment that occurs on the project.
   - **Note:** We trigger backend api for sending interactions after interaction generation by AI. The backend service loads the interactions from master_project_ai_interaction table into a seperate table for table managed by backend and then send the interactions to project managers. 

7. **master_ai_request**
   - **Description:** This table tracks requests made to the AI service, including their status and processing times.

8. **master_ai_llm_logs**
   - **Description:** This table logs interactions with the language model, capturing input, output, and performance metrics.

9. **master_ai_knowledge_base**
   - **Description:** This table stores metadata for all the embeddings that the AI has savedn in our vector database. We have better knowledge better control over the embeddings that we create by following this approach.

10. **master_intent_framework**
    - **Description:** This table defines the framework for intents used in assessments and interactions, categorizing various intents for better management.

11. **master_intent_framework_company**
    - **Description:** This table contains mapping record of our intent frameworks with specific companies.

12. **master_intent**
    - **Description:** This table contains the list of intents along with other realted information for each framework that will be used in ingestion, summary, assessment, interactions.

13. **master_document_type_mapping**
    - **Description:** This table contains list of document along with their description which is used by AI system to know how to interpret the raw data based on thier source.

## Queries to retrieve data generated by AI:
**Fetch Latest Summary**
1. select * from certaintimaster.master_project_ai_summary where projectId = '' and status = 'active';
2. select * from certaintimaster.master_project_ai_summary_sections where projectId = '' and status = 'active';
3. select * from certaintimaster.master_project_ai_summary_source where projectId = '' and status = 'active';

**Fetch Latest Assessment and Qre**
1. select * from certaintimaster.master_project_ai_assessment where projectId = '' and status = 'active';
2. select * from certaintimaster.master_project_assessment_details where projectId = '' and status = 'active';

**Fetch Interactions for Latest Assessment**
3. select * from certaintimaster.master_project_ai_interaction where project_ai_assessment_id = '<`id` from master_project_ai_assessment>';

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

Proprietary - All rights reserved by CertaintiAI

## Support

For support and questions, please contact the development team or create an issue in the repository.
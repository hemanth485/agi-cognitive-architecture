"""AGI Cognitive Architecture core package.

A modular, inspectable research scaffold. Not a claim of achieved AGI.
"""
from .agent import Agent
from .memory import EpisodicMemory, SemanticMemory, WorkingMemory
from .planner import Goal, Planner
from .safety import SafetyLayer
from .world_model import WorldModel
from .cognitive_cycle import CognitiveCycle
from .config import AgentConfig
from .attention import AttentionMechanism
from .curiosity import CuriosityModule
from .drives import DriveSystem
from .learning import QLearner, DynaAgent
from .tools import ToolRegistry
from .evaluation import EvalSuite, default_suite
from .configurator import Configurator
from .options import Option, OptionLibrary
from .consolidation import Consolidator
from .cost_critic import CostCritic
from .generalization import EvalCard
from .blueprint_agent import BlueprintAgent
from .llm_backend import ChatBackend, MockChatBackend, backend_from_env
from .tool_agent import ToolAgent
from .vector_memory import VectorMemory, TfidfEmbedder
from .rag import RagPipeline

__all__ = ["Agent","EpisodicMemory","SemanticMemory","WorkingMemory","Goal",
           "Planner","SafetyLayer","WorldModel","CognitiveCycle","AgentConfig",
           "AttentionMechanism","CuriosityModule","DriveSystem","QLearner",
           "DynaAgent","ToolRegistry","EvalSuite","default_suite","Configurator","Option",
           "OptionLibrary","Consolidator","CostCritic","EvalCard","BlueprintAgent",
           "ChatBackend","MockChatBackend","backend_from_env","ToolAgent",
           "VectorMemory","TfidfEmbedder","RagPipeline"]
__version__ = "0.5.0"

import pytest
from pathlib import Path
import pandas as pd
from unittest.mock import patch, MagicMock
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestDataEngineerAgent:
    """Tests for Data Engineer agent."""
    
    @pytest.fixture
    def sample_csv(self, tmp_path):
        """Create a sample CSV file for testing."""
        test_data = pd.DataFrame({
            'id': range(100),
            'value': [i * 2 for i in range(100)],
            'category': ['A', 'B'] * 50,
            'missing_col': [None if i % 5 == 0 else i for i in range(100)]
        })
        
        test_file = tmp_path / "test_sample.csv"
        test_data.to_csv(test_file, index=False)
        return test_file
    
    @pytest.fixture
    def mock_claude_response(self):
        """Mock Claude API response."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Test analysis: Data looks good.")]
        mock_response.usage.input_tokens = 100
        mock_response.usage.output_tokens = 50
        return mock_response
    
    def test_data_profiling(self, sample_csv, mock_claude_response):
        """Test that data profiling works correctly."""
        with patch('anthropic.Anthropic') as mock_anthropic:
            # Setup mock
            mock_client = MagicMock()
            mock_client.messages.create.return_value = mock_claude_response
            mock_anthropic.return_value = mock_client
            
            from agents.data_engineer import DataEngineerAgent
            
            agent = DataEngineerAgent(project_id="test-001")
            result = agent.execute({"data_path": str(sample_csv)})
            
            # Assertions
            assert result['status'] == 'success'
            assert 'profile' in result
            assert result['profile']['basic_info']['rows'] == 100
            assert result['profile']['basic_info']['columns'] == 4
            assert 'ai_analysis' in result
    
    def test_profile_data_method(self, sample_csv, mock_claude_response):
        """Test the _profile_data method directly."""
        with patch('anthropic.Anthropic') as mock_anthropic:
            mock_client = MagicMock()
            mock_anthropic.return_value = mock_client
            
            from agents.data_engineer import DataEngineerAgent
            
            agent = DataEngineerAgent(project_id="test-002")
            df = pd.read_csv(sample_csv)
            profile = agent._profile_data(df)
            
            # Check basic info
            assert profile['basic_info']['rows'] == 100
            assert profile['basic_info']['columns'] == 4
            
            # Check columns info
            assert 'id' in profile['columns']
            assert 'value' in profile['columns']
            assert 'category' in profile['columns']
            assert 'missing_col' in profile['columns']
            
            # Check missing values
            assert profile['columns']['missing_col']['missing_count'] == 20  # Every 5th value
            
            # Check numeric summary
            assert 'value' in profile['numeric_summary']
            assert profile['numeric_summary']['value']['mean'] == 99.0  # Mean of 0,2,4,...,198
    
    def test_missing_data_path_raises_error(self, mock_claude_response):
        """Test that missing data_path raises ValueError."""
        with patch('anthropic.Anthropic') as mock_anthropic:
            mock_client = MagicMock()
            mock_anthropic.return_value = mock_client
            
            from agents.data_engineer import DataEngineerAgent
            
            agent = DataEngineerAgent(project_id="test-003")
            
            with pytest.raises(ValueError, match="data_path not provided"):
                agent.execute({})


class TestBaseAgent:
    """Tests for Base Agent."""
    
    def test_cost_tracking(self):
        """Test that API costs are tracked correctly."""
        with patch('anthropic.Anthropic') as mock_anthropic:
            mock_response = MagicMock()
            mock_response.content = [MagicMock(text="Test response")]
            mock_response.usage.input_tokens = 1000
            mock_response.usage.output_tokens = 500
            
            mock_client = MagicMock()
            mock_client.messages.create.return_value = mock_response
            mock_anthropic.return_value = mock_client
            
            from agents.base_agent import BaseAgent
            
            # Create concrete implementation for testing
            class TestAgent(BaseAgent):
                def execute(self, context):
                    return self._call_claude(
                        messages=[{"role": "user", "content": "test"}],
                        system="test"
                    )
            
            agent = TestAgent(project_id="test", agent_name="TestAgent")
            result = agent.execute({})
            
            # Check cost calculation
            # Input: (1000 / 1_000_000) * 3.00 = 0.003
            # Output: (500 / 1_000_000) * 15.00 = 0.0075
            # Total: 0.0105
            assert abs(agent.cost - 0.0105) < 0.0001


class TestSettings:
    """Tests for configuration settings."""
    
    def test_settings_load(self):
        """Test that settings can be loaded."""
        from config.settings import settings
        
        assert hasattr(settings, 'anthropic_api_key')
        assert hasattr(settings, 'wandb_api_key')
        assert hasattr(settings, 'database_url')
        assert hasattr(settings, 'temp_upload_dir')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

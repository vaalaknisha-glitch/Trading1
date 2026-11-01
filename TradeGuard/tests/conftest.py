def pytest_configure(config):
    config.addinivalue_line('markers', 'new_defaults: run with the settings defaults of the owner 1.11 plan')

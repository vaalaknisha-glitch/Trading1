def pytest_configure(config):
    config.addinivalue_line('markers', 'new_defaults: run with the settings defaults of the owner 1.11 plan')
    config.addinivalue_line('markers', 'rr_defaults: run with the settings defaults of the owner 2.11 strategy «1 к 3»')

resource "azurerm_kubernetes_cluster" "main" {
  name                = "argumentation-aks"
  location            = azurerm_resource_group.main.location
  resource_group_name = azurerm_resource_group.main.name
  dns_prefix          = "argumentation-aks"
  sku_tier            = "Free"   # no SLA charge — correct choice for a thesis project

  default_node_pool {
    name       = "system"
    node_count = 1
    vm_size    = var.aks_node_vm_size
    upgrade_settings {
      max_surge = "10%"
    }
  }

  identity {
    type = "SystemAssigned"
  }

  tags = {
    project = "argumentation-system"
  }
}

output "aks_cluster_name" {
  value = azurerm_kubernetes_cluster.main.name
}

output "aks_kube_config_raw" {
  value     = azurerm_kubernetes_cluster.main.kube_config_raw
  sensitive = true
}
